"""Small auditable adapters for the pinned public source archives."""

from concurrent.futures import ThreadPoolExecutor
from html import unescape
from pathlib import Path
import csv
import io
import re
import subprocess
import tarfile
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
import zipfile

from .schemas import atomic_bytes, canonical_license, file_hash, read_json, write_json
from .u2_spec import COMMONS_API, COMMONS_UA, FLEURS_BASE, FLEURS_CONFIG, FSD_PAGE
from .range_zip import HTTPPart, RangeZipReader

_FSD_META = "FSD50K.metadata.zip"
_FSD_LABELS = "FSD50K.ground_truth.zip"
_FSD_RECORD_API = "https://zenodo.org/api/records/4060432"


def fetch_file(url, destination, *, length=None, checksum=None):
    """Keep the verified cache or download atomically with curl's redirect handling."""
    destination = Path(destination)

    def valid(path):
        if not path.is_file() or not path.stat().st_size:
            return False
        if length is not None and path.stat().st_size != length:
            return False
        if checksum is not None:
            encoding, expected = checksum.split(":", 1)
            if file_hash(path, encoding) != expected:
                return False
        return True

    if valid(destination):
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(destination.suffix + ".part")
    if valid(temp) and length is not None:
        temp.replace(destination)
        return destination
    if length is not None and temp.is_file() and temp.stat().st_size >= length:
        temp.unlink()
    curl = ["curl.exe", "-fsSL", "--retry", "3", "--retry-all-errors", "--connect-timeout", "25",
            "--speed-limit", "1024", "--speed-time", "70", "-A", COMMONS_UA]
    if length is not None and temp.exists():
        curl.extend(["--continue-at", "-"])
    subprocess.run([*curl, "-o", str(temp), url], check=True)
    if not valid(temp):
        raise ValueError(f"Length or upstream hash mismatch: {url}")
    temp.replace(destination)
    return destination


def fsd_url(key):
    if key.startswith("FSD50K.dev_audio."):
        return f"{_FSD_RECORD_API}/files/{key}/content"
    return f"{FSD_PAGE}/files/{key}?download=1"


def fsd_metadata(root, *, split="eval", offline=False):
    if split not in {"eval", "dev"}:
        raise ValueError(f"Unknown FSD50K split: {split}")
    record_path = root / "fsd_record.json"
    if not offline:
        fetch_file(_FSD_RECORD_API, record_path)
    record = read_json(record_path)
    if str(record["id"]) != "4060432":
        raise ValueError("FSD release identifier mismatch")
    files = {item["key"]: item for item in record["files"]}

    def open_archive(key):
        path = root / key
        length, checksum = files[key]["size"], files[key]["checksum"]
        if offline:
            method, expected = checksum.split(":", 1)
            if path.stat().st_size != length or file_hash(path, method) != expected:
                raise ValueError(f"FSD50K metadata bytes disagree with the pinned record: {key}")
        else:
            fetch_file(fsd_url(key), path, length=length, checksum=checksum)
        return zipfile.ZipFile(path)

    with open_archive(_FSD_META) as archive:
        names = [name for name in archive.namelist() if name.endswith(f"{split}_clips_info_FSD50K.json")]
        if len(names) != 1:
            raise ValueError(f"Missing unique FSD50K {split} clip metadata")
        import json
        metadata = json.loads(archive.read(names[0]))
    with open_archive(_FSD_LABELS) as archive:
        raw = archive.read(f"FSD50K.ground_truth/{split}.csv")
        table = {row["fname"]: row for row in csv.DictReader(io.StringIO(raw.decode("utf-8")))}
    return files, metadata, table


def fsd_archive(files, split="eval"):
    prefix = f"FSD50K.{split}_audio"
    keys = sorted(key for key in files if key.startswith(prefix + ".") and key != prefix + ".zip")
    keys.append(prefix + ".zip")
    def open_part(key):
        return HTTPPart(fsd_url(key), version=files[key]["checksum"], length=files[key]["size"])
    with ThreadPoolExecutor(max_workers=len(keys)) as pool:
        parts = list(pool.map(open_part, keys))
    return RangeZipReader(parts)


def fleurs_files(root, split, checks):
    entries = {
        "card": (root / "fleurs_card.md", f"{FLEURS_BASE}/README.md"),
        "tsv": (root / f"{split}.tsv", f"{FLEURS_BASE}/data/{FLEURS_CONFIG}/{split}.tsv"),
        "archive": (root / f"{split}.tar.gz", f"{FLEURS_BASE}/data/{FLEURS_CONFIG}/audio/{split}.tar.gz"),
    }

    def retrieve(item):
        label, (path, url) = item
        spec = checks.get(label, {})
        sha = spec.get("sha256")
        fetch_file(url, path, length=spec.get("length"), checksum=f"sha256:{sha}" if sha else None)
        return label, (path, url)

    with ThreadPoolExecutor(max_workers=3) as pool:
        entries = dict(pool.map(retrieve, entries.items()))
    return entries


def fleurs_rows(tsv):
    with Path(tsv).open(encoding="utf-8", newline="") as stream:
        return {row[1]: {
            "row_id": index, "sentence_id": row[0], "take_id": row[1], "raw_text": row[2],
            "tsv_normalized_text": row[3], "tsv_duration_samples": int(row[5]), "gender": row[6],
        } for index, row in enumerate(csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE), 1)}


def extract_takes(archive_path, split, takes, destination):
    missing = {f"{split}/{take}" for take in takes}
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            if member.name in missing and member.isfile():
                data = archive.extractfile(member).read()
                target = destination / Path(member.name).name
                if not target.is_file() or target.read_bytes() != data:
                    atomic_bytes(target, data)
                missing.remove(member.name)
                if not missing:
                    break
    if missing:
        raise ValueError(f"FLEURS members missing: {sorted(missing)}")


def commons_info(root, titles):
    receipt = root / "commons_imageinfo.json"
    titles = set(titles)
    if receipt.is_file():
        raw = read_json(receipt)
        if titles <= {page["title"] for page in raw["query"]["pages"]}:
            return raw
    params = {"action": "query", "format": "json", "formatversion": 2, "prop": "imageinfo|revisions",
              "rvprop": "ids|timestamp", "iiprop": "url|size|sha1|timestamp|extmetadata|mime",
              "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|ImageDescription|Credit|"
                                     "UsageTerms|AttributionRequired|Copyrighted",
              "titles": "|".join(sorted(titles))}
    request = Request(COMMONS_API + "?" + urlencode(params), headers={"User-Agent": COMMONS_UA})
    with urlopen(request, timeout=45) as response:
        import json
        snapshot = json.load(response)
    if {page["title"] for page in snapshot.get("query", {}).get("pages", [])} != titles:
        raise ValueError("Commons file title or API response mismatch")
    write_json(receipt, snapshot)
    return snapshot


def readable_html(value):
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", value or ""))).strip()


def checked_commons(page):
    info = page["imageinfo"][0]
    revision = page["revisions"][0]
    ext = {field: value["value"] for field, value in info["extmetadata"].items()}
    spdx = canonical_license(ext.get("LicenseUrl"))
    if ext.get("LicenseShortName") != {"CC0-1.0": "CC0", "CC-BY-4.0": "CC BY 4.0"}[spdx]:
        raise ValueError(f"Inconsistent Commons license metadata: {page['title']}")
    artist = readable_html(ext.get("Artist"))
    if not artist or not readable_html(ext.get("Credit")):
        raise ValueError(f"Missing artist or source: {page['title']}")
    download = urlsplit(info["url"])
    if download.scheme != "https" or download.hostname != "upload.wikimedia.org":
        raise ValueError(f"Unexpected Commons media URL: {info['url']}")
    source_sha = info["sha1"]
    sha1 = source_sha if len(source_sha) == 40 else f"{int(source_sha, 36):040x}"
    return info, revision, ext, artist, spdx, sha1
