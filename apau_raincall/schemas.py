"""Stable source and render evidence shared by the RainCall commands."""

from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

SCHEMA_VERSION = 1
CC_LICENSES = {
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
}
LICENSES = dict(CC_LICENSES, **{"Apache-2.0": "https://www.apache.org/licenses/LICENSE-2.0"})
REJECT_DESCRIPTION = re.compile(
    r"\b(synthesi[sz](?:ed|er|es|ing)|synthetic|compilation|sound library compilation|"
    r"generated (?:by|using|with)|text.to.speech|sampling plus)\b", re.I)
REQUIRED_ASSET = {
    "asset_id", "corpus", "revision", "source_item_id", "title", "creator", "source_page_url",
    "download_url", "license_spdx", "license_url", "attribution_text", "license_evidence_path",
    "license_evidence_sha256", "retrieved_utc", "modifications", "notice_path",
    "archive_parts", "member_path", "member_crc32", "original_sha256", "decoded_pcm_sha256",
    "native_sr", "channels", "frames", "recording_kind", "original_path", "slots",
}
REQUIRED_DIALOGUE = {
    "split", "tsv_sha256", "row_id", "sentence_id", "raw_text", "selected_text", "take_id",
    "voice_group", "identity_basis", "role_review_ids", "excerpt_native_samples", "gender",
}
REQUIRED_USE = {
    "asset_id", "source_sample_range", "output_id", "output_sample_range_48k", "role",
    "bus", "rir_id", "processing_recipe_id", "seed", "evidence_ids",
}


def now_utc():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def file_hash(path, method="sha256"):
    with Path(path).open("rb") as stream:
        return file_digest(stream, method).hexdigest()


def strict_json(value, label="JSON"):
    def no_duplicates(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"Duplicate JSON key in {label}")
        return result

    def invalid(value):
        raise ValueError(f"Nonfinite JSON value {value} in {label}")

    def finite_float(raw):
        number = float(raw)
        return number if math.isfinite(number) else invalid(raw)

    return json.loads(value, object_pairs_hook=no_duplicates, parse_constant=invalid,
                      parse_float=finite_float)


def read_json(path):
    return strict_json(Path(path).read_text(encoding="utf-8-sig"), path)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_bytes(value)
    temporary.replace(path)


def write_json(path, value):
    atomic_bytes(path, json_bytes(value))


def canonical_license(url):
    """Match exact CC 4.0 BY or CC 1.0 Zero, including official deed URLs."""
    if not isinstance(url, str):
        raise ValueError("Missing original license URL")
    parsed = urlsplit(url.strip())
    if (parsed.scheme not in {"http", "https"} or parsed.netloc.lower() not in
            {"creativecommons.org", "www.creativecommons.org"} or parsed.query or parsed.fragment):
        raise ValueError(f"Unapproved license URL: {url}")
    path = parsed.path.rstrip("/")
    path = re.sub(r"/(?:deed(?:\.[a-zA-Z_-]+)?|legalcode(?:\.[a-zA-Z_-]+)?)$", "", path)
    for spdx, canonical in CC_LICENSES.items():
        if path == urlsplit(canonical).path.rstrip("/"):
            return spdx
    raise ValueError(f"Unapproved license URL: {url}")


def resolve_inside(base, relative):
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"Path is outside locked directory: {relative}")
    return path


def validate_uses(assets, uses, output_frames=None):
    index = {asset["asset_id"]: asset for asset in assets}
    for use in uses:
        if REQUIRED_USE - use.keys() or use["asset_id"] not in index:
            raise ValueError(f"Malformed use: {use}")
        asset = index[use["asset_id"]]
        limit_out = output_frames[use["output_id"]] if output_frames is not None else 576000
        for key, limit in (("source_sample_range", asset["frames"]),
                           ("output_sample_range_48k", limit_out)):
            left, right = use[key]
            if not (type(left) is type(right) is int and 0 <= left < right <= limit):
                raise ValueError(f"Out-of-range {key}: {use}")
        if use["rir_id"] is not None and (
                use["rir_id"] not in index or index[use["rir_id"]]["recording_kind"] != "measured_rir"):
            raise ValueError(f"Unverified RIR: {use}")
