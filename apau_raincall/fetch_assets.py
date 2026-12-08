"""Acquisition, source lock, strict evidence recheck, and attribution export."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote, urlencode
import re
import shutil
import subprocess
import zlib

import numpy as np

from .audio_ops import decode, f0_track, inspect_file, pcm_hash, pitch_summary, read_excerpt, spatial_metrics
from .range_zip import RangeZipReader
from .schemas import (
    LICENSES, REQUIRED_ASSET, REQUIRED_DIALOGUE, REJECT_DESCRIPTION, SCHEMA_VERSION,
    atomic_bytes, canonical_license, file_hash, json_bytes, now_utc, read_json, resolve_inside,
    validate_uses, write_json,
)
from .source_io import (
    checked_commons, commons_info, extract_takes, fetch_file, fleurs_files, fleurs_rows, fsd_archive,
    fsd_metadata, fsd_url, readable_html,
)
from .u2_spec import (
    CURATION, FILE_SECONDS, FLEURS_COMMIT, FSD_RECORD, LEGAL_BYTES, MINIMUM_SLOTS, PACKAGE_ROOT,
    PILOT_SECONDS, SLR_PAGE, SLR_URL,
)

_COMMON_CHANGES = "Sample-accurate crop and fades, level adjustment, optional EQ, pan, measured room convolution, and 48 kHz resampling."
_FLEURS_CREDIT = "Google FLEURS contributors and anonymous cmn_hans_cn readers"
_SLR_CREDIT = "OpenSLR SLR28 RIRS_NOISES release contributors"
_HEX_SHA256 = re.compile(r"[a-f0-9]{64}")


def _rel(path, base):
    return Path(path).resolve().relative_to(Path(base).resolve()).as_posix()


def _local(path, base=PACKAGE_ROOT):
    return resolve_inside(Path(base), path)


def _assets_dir(root):
    return root / "manifests"


def _receipt(root, asset_id):
    return _assets_dir(root) / f"{asset_id}.json"


def _assert_real(description):
    if (not description or REJECT_DESCRIPTION.search(description) or
            re.search(r"\b(?:made with Audacity|with SoX|sox\s+-n)\b", description, re.I)):
        raise ValueError(f"Recording description is absent or disqualifying: {description}")


def _checked_media(path, expected_crc=None):
    if expected_crc is not None and zlib.crc32(path.read_bytes()) != expected_crc:
        raise ValueError(f"Archive CRC32 mismatch: {path}")
    data, rate = decode(path)
    return data, rate


def _raw_receipt(root, asset, path, evidence, *, data=None, rate=None):
    if data is None:
        frames, rate, channels, digest = inspect_file(path)
    else:
        frames, channels, digest = len(data), data.shape[1], pcm_hash(data)
    if path.suffix.lower() == ".webm":
        if data is None:
            data, _ = decode(path)
        target = root / "decoded" / f"{asset['asset_id']}.npy"
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(".writing")
        with temp.open("wb") as handle:
            np.save(handle, np.ascontiguousarray(data, dtype="<f8"), allow_pickle=False)
        temp.replace(target)
        asset["decoded_cache"] = {"path": _rel(target, root), "sha256": file_hash(target), "format": "NPY-f64le"}
        evidence["decoded_cache"] = asset["decoded_cache"]
    kind = asset["recording_kind"]
    if kind == "dialogue" and (rate != 16000 or channels != 1):
        raise ValueError(f"Dialogue source must be native 16 kHz mono: {path}")
    if "rain_bed" in asset["slots"]:
        minimum_seconds = asset.get("minimum_bed_seconds", 48)
        if channels != 2 or rate < 44100 or frames < rate * minimum_seconds:
            raise ValueError(f"Rain bed is not ≥{minimum_seconds} s native stereo at ≥44.1 kHz: {path}")
        starts = np.linspace(0, frames - 6 * rate, 10, dtype=int)
        sample = np.concatenate([read_excerpt(path, start, start + 6 * rate)[::4] for start in starts])
        spatial = spatial_metrics(sample)
        if not (-45 < spatial["side_to_mid_db"] < 12 and -.6 < spatial["lr_correlation"] < .999):
            raise ValueError(f"Potential copied, inverted, or artificial stereo: {path}")
        asset["native_stereo_metrics"] = spatial
        asset["duration_s"] = frames / rate
    source = root / "evidence" / f"{asset['asset_id']}.json"
    write_json(source, evidence)
    timestamp = _receipt(root, asset["asset_id"])
    retrieval = read_json(timestamp).get("retrieved_utc") if timestamp.exists() else None
    asset.update({
        "retrieved_utc": retrieval or now_utc(), "original_path": _rel(path, root),
        "source_evidence": _rel(source, root), "license_evidence_sha256": file_hash(source),
        "original_sha256": file_hash(path), "decoded_pcm_sha256": digest,
        "native_sr": rate, "channels": channels, "frames": frames,
        "modifications": asset.get("modifications", _COMMON_CHANGES),
        "duration_s": frames / rate,
    })
    write_json(timestamp, asset)
    return asset


def _asset(identifier, corpus, revision, item, title, creator, source, download, spdx, original_license,
           spec, *, parts=(), member=None, crc=None, notice=None):
    return {"asset_id": identifier, "corpus": corpus, "revision": revision, "source_item_id": str(item),
            "title": title, "creator": creator, "source_page_url": source, "download_url": download,
            "license_spdx": spdx, "license_url": original_license,
            "attribution_text": f"{title} — {creator}. {LICENSES[spdx]}. Processing: {_COMMON_CHANGES}",
            "notice_path": notice, "archive_parts": list(parts), "member_path": member,
            "member_crc32": f"{crc:08x}" if crc is not None else None,
            "recording_kind": spec["kind"], "slots": spec["slots"], "curation_note": spec["note"],
            **({"minimum_bed_seconds": spec["minimum_bed_seconds"]} if "minimum_bed_seconds" in spec else {})}


def _fleurs(root, config):
    outputs = []
    for split, split_config in config.items():
        requested = split_config["takes"]
        files = fleurs_files(root, split, split_config["checks"])
        if not requested:
            continue
        staged_tsv = files["tsv"][0]
        row_by_take = fleurs_rows(staged_tsv)
        paths = root / "originals" / "fleurs" / split
        extract_takes(files["archive"][0], split, (item["take"] for item in requested), paths)
        card = files["card"][0].read_text(encoding="utf-8")
        if not re.search(r"(?m)^license:\s*\n-\s*cc-by-4\.0\s*$", card):
            raise ValueError("Pinned FLEURS card does not specify CC BY 4.0")
        source_index = {key: {
            "path": _rel(path, root), "url": url, "sha256": file_hash(path),
            "content_length": path.stat().st_size,
        } for key, (path, url) in files.items()}
        container = files["archive"][1]
        part = dict(disk_no=0, url=container, content_length=source_index["archive"]["content_length"],
                    etag_or_version=FLEURS_COMMIT)
        for selection in requested:
            take = selection["take"]
            row = row_by_take[take]
            text = selection.get("text", row["raw_text"])
            if not text or text not in row["raw_text"]:
                raise ValueError(f"Selected FLEURS text must occur contiguously in one TSV row: {take}")
            asset_id = f"fleurs_{split}_{Path(take).stem}"
            media = paths / take
            audio, rate = decode(media)
            begin, end = selection["samples"]
            if not 0 <= begin < end <= len(audio) or len(audio) != row["tsv_duration_samples"]:
                raise ValueError(f"FLEURS selected span or TSV duration mismatch: {take}")
            pitch = f0_track(audio[begin:end], rate)[1]
            asset = _asset(asset_id, "FLEURS", FLEURS_COMMIT, take, text, _FLEURS_CREDIT,
                           "https://huggingface.co/datasets/google/fleurs/tree/" + FLEURS_COMMIT,
                           container, "CC-BY-4.0", LICENSES["CC-BY-4.0"],
                           {"kind": "dialogue", "slots": ["dialogue"], "note": selection["note"]},
                           parts=[part], member=f"{split}/{take}", crc=zlib.crc32(media.read_bytes()))
            asset.update(row, split=split, tsv_sha256=source_index["tsv"]["sha256"], selected_text=text,
                         voice_group=selection["voice"], identity_basis=selection["identity"],
                         official_speaker_id=None, role_review_ids=selection.get("role_review_ids", []),
                         excerpt_native_samples=[begin, end], excerpt_f0=pitch_summary(pitch),
                         curation_asr_text=selection.get("curation_asr_text"))
            if selection.get("counterfactual_only"):
                asset["counterfactual_only"] = selection["counterfactual_only"]
            outputs.append(_raw_receipt(root, asset, media, {
                "corpus": "FLEURS", "revision": FLEURS_COMMIT, "license_url": asset["license_url"],
                "source_files": source_index, "tsv_row": row, "speaker_id_provided": False,
                "selected_text": text, "excerpt_native_samples": [begin, end],
                "voice_group_review": selection["identity"],
            }, data=audio, rate=rate))
    return outputs


def _fsd(root, selections, split="eval"):
    if not selections:
        return [], []
    files, metadata, labels = fsd_metadata(root, split=split)
    corpus = f"FSD50K.{split}"
    valid = []
    rejects = []
    for spec in selections:
        source = str(spec["id"])
        try:
            item = metadata[source]
            spdx = canonical_license(item["license"])
            description = readable_html(item["description"])
            _assert_real(f"{item['title']} {description}")
            classes = set(labels[source]["labels"].split(","))
            if (not description or not item["uploader"] or "Speech_synthesizer" in classes or
                    ("Music" in classes and not spec.get("documented_music_false_positive") and
                     not (spec["kind"] == "recorded_music" and spec.get("recording_and_composition_rights")))):
                raise ValueError("Uncertain description, creator, synthesis or music label")
            valid.append((spec, source, spdx, item))
        except (KeyError, ValueError) as error:
            rejects.append(f"FSD50K {source}: {error}")

    def cached_is_valid(source):
        manifest = _receipt(root, "fsd_" + source)
        path = root / "originals" / "fsd" / f"{source}.wav"
        return (manifest.is_file() and path.is_file() and
                read_json(manifest)["corpus"] == corpus and
                zlib.crc32(path.read_bytes()) == int(read_json(manifest)["member_crc32"], 16))

    archive = None
    if not all(cached_is_valid(source) for _, source, _, _ in valid):
        archive = fsd_archive(files, split)

    def one(selection):
        spec, source, spdx, item = selection
        asset_id = "fsd_" + source
        member_name = f"FSD50K.{split}_audio/{source}.wav"
        media = root / "originals" / "fsd" / f"{source}.wav"
        previous = _receipt(root, asset_id)
        if archive is None and previous.exists():
            saved = read_json(previous)
            crc = int(saved["member_crc32"], 16)
            parts = saved["archive_parts"]
            member_disk, member_offset = saved["member_disk"], saved["member_disk_offset"]
        else:
            info = archive.members[member_name]
            crc, parts = info.crc32, archive.archive_parts
            member_disk, member_offset = info.disk_no, info.offset
        if not media.is_file() or zlib.crc32(media.read_bytes()) != crc:
            if archive is None:
                raise ValueError(f"Cached file failed CRC32, re-fetch archive for {asset_id}")
            atomic_bytes(media, archive.read(member_name))
        audio, rate = _checked_media(media, crc)
        download = parts[member_disk]["url"]
        source_url = f"https://freesound.org/people/{quote(item['uploader'], safe='')}/sounds/{source}/"
        asset = _asset(asset_id, corpus, FSD_RECORD, source, item["title"], item["uploader"],
                       source_url, download, spdx, item["license"], spec,
                       parts=parts, crc=crc, member=member_name)
        asset.update(member_disk=member_disk, member_disk_offset=member_offset)
        if spec["kind"] == "recorded_music":
            asset["recording_and_composition_rights"] = spec["recording_and_composition_rights"]
        return _raw_receipt(root, asset, media, {
            "corpus": corpus, "revision": FSD_RECORD, "source_item_id": source,
            "license_url": item["license"], "metadata_item": item, "labels": labels[source],
            "archive_checksums": {key: files[key]["checksum"] for key in files if
                                  key in {"FSD50K.metadata.zip", "FSD50K.ground_truth.zip"}},
            "archive_parts": parts, "member_crc32": asset["member_crc32"],
            "member_disk": member_disk, "member_disk_offset": member_offset,
            **({"recording_and_composition_rights": asset["recording_and_composition_rights"]}
               if spec["kind"] == "recorded_music" else {}),
        }, data=audio, rate=rate)

    return _collect(one, valid, 5, "FSD50K", rejects)


def _preview_record(html, identifier):
    page = html.decode("utf-8")
    url = re.search(r"https://cdn\.freesound\.org/previews/\d+/" +
                    str(identifier) + r"_\d+-hq\.mp3", page)
    license = re.search(r'<a title="Go to the full license text" href="([^"]+)"', page)
    if not url or not license:
        raise ValueError("Freesound full license or high-quality preview missing")
    return url[0], license[1]


def _fsd_previews(root, selections):
    """Acquire vetted catalog previews that retain the two recorded rain channels."""
    if not selections:
        return [], []
    cache = {split: fsd_metadata(root, split=split, offline=True)[1]
             for split in sorted({spec["split"] for spec in selections})}

    def one(spec):
        identifier = str(spec["id"])
        item = cache[spec["split"]][identifier]
        spdx = canonical_license(item["license"])
        _assert_real(f"{item['title']} {readable_html(item['description'])}")
        expected_page = f"https://freesound.org/people/{quote(item['uploader'], safe='')}/sounds/{identifier}/"
        document = fetch_file(expected_page, root / "evidence" / f"fs_preview_{identifier}.html")
        download, license = _preview_record(document.read_bytes(), identifier)
        if canonical_license(license) != spdx:
            raise ValueError("Archive license and current Freesound item license disagree")
        local = fetch_file(download, root / "originals" / "freesound_previews" / f"{identifier}.mp3")
        audio, rate = decode(local)
        spatial = spatial_metrics(audio[::5])
        if (audio.shape[1] != 2 or rate < 44100 or len(audio) < rate * 12 or
                not -.6 < spatial["lr_correlation"] < .999 or not -45 < spatial["side_to_mid_db"] < 12):
            raise ValueError("The official preview does not retain an eligible stereo recording")
        asset = _asset(f"fs_preview_{identifier}", "Freesound", FSD_RECORD, identifier, item["title"], item["uploader"],
                       expected_page, download, spdx, license, spec)
        asset["original_media_type"] = "Official Freesound high-quality stereo preview"
        asset["catalog_split"] = spec["split"]
        asset["upstream_page_evidence"] = _rel(document, root)
        asset["native_stereo_metrics"] = spatial
        return _raw_receipt(root, asset, local, {
            "corpus": "Freesound", "revision": FSD_RECORD, "license_url": license, "metadata_item": item,
            "catalog_split": spec["split"], "upstream_page_sha256": file_hash(document), "preview_url": download,
            "downloaded_media": "Official stereo preview generated from the field recording",
        }, data=audio, rate=rate)

    return _collect(one, selections, 4, "Freesound recorded weather")


def _commons(root, selections):
    if not selections:
        return [], []
    pages = commons_info(root, [spec["title"] for spec in selections])
    indexed = {page["title"]: page for page in pages["query"]["pages"]}

    def one(spec):
        page = indexed[spec["title"]]
        info, revision, ext, creator, spdx, upstream_sha1 = checked_commons(page)
        description = readable_html(ext.get("ImageDescription"))
        _assert_real(description)
        source_id = str(page["pageid"])
        asset_id = "commons_" + source_id
        media = root / "originals" / "commons" / (source_id + Path(page["title"]).suffix.lower())
        fetch_file(info["url"], media, length=info["size"], checksum=f"sha1:{upstream_sha1}")
        asset = _asset(asset_id, "Wikimedia Commons", str(revision["revid"]), source_id,
                       page["title"][5:], creator, "https://commons.wikimedia.org/w/index.php?" +
                       urlencode({"title": page["title"], "oldid": revision["revid"]}), info["url"],
                       spdx, ext["LicenseUrl"], spec)
        return _raw_receipt(root, asset, media, {
            "corpus": "Wikimedia Commons", "revision": str(revision["revid"]),
            "license_url": ext["LicenseUrl"], "imageinfo_page": page, "upstream_sha1": upstream_sha1,
        })

    return _collect(one, selections, 1, "Commons")


def _slr(root, spec):
    if not spec["takes"]:
        return []
    paths = root / "slr28"
    archive = None
    bundle_path = paths / "archive_evidence.json"
    if not bundle_path.exists():
        archive = RangeZipReader(spec.get("url", SLR_URL))
        policy = {}
        for label, member in spec["documents"].items():
            contents = archive.read(member)
            destination = paths / (label + ".txt")
            atomic_bytes(destination, contents)
            entry = archive.members[member]
            policy[label] = {"member": member, "crc32": f"{entry.crc32:08x}",
                             "sha256": file_hash(destination), "path": _rel(destination, root)}
        # The SLR28 archive has a README and no top-level LICENSE or NOTICE.
        # Its pointsource_noises LICENSE pertains to a different subset.
        release = fetch_file(SLR_PAGE, paths / "RELEASE.html")
        if not re.search(r"(?is)License:</b>\s*Apache 2\.0", release.read_text(encoding="utf-8")):
            raise ValueError("OpenSLR release page does not identify Apache 2.0")
        license_url = LICENSES["Apache-2.0"]
        license_path = fetch_file(license_url, paths / "LICENSE.txt")
        for label, url, path in (("RELEASE", SLR_PAGE, release), ("LICENSE", license_url, license_path)):
            policy[label] = {"url": url, "sha256": file_hash(path), "path": _rel(path, root)}
        if spec.get("air_source"):
            upstream = spec["air_source"]
            strong = RangeZipReader(upstream["url"])
            contents = strong.read(upstream["license_member"])
            if b"Permission is hereby granted" not in contents:
                raise ValueError("Aachen original terms are missing the permissive MIT grant")
            license_copy = paths / "AIR_LICENSE.txt"
            atomic_bytes(license_copy, contents)
            policy["AIR_LICENSE"] = {"url": upstream["url"], "member": upstream["license_member"],
                                     "sha256": file_hash(license_copy), "path": _rel(license_copy, root)}
        write_json(bundle_path, {"archive_parts": archive.archive_parts, "documents": policy})

    bundle = read_json(bundle_path)
    license_path = _local(bundle["documents"]["LICENSE"]["path"], root)
    readme_path = _local(bundle["documents"]["README"]["path"], root)
    listing = _local(bundle["documents"]["REAL_RIR_LIST"]["path"], root)
    if "Apache License" not in license_path.read_text(encoding="utf-8", errors="replace"):
        raise ValueError("OpenSLR archive license text did not match Apache License")
    if not readme_path.stat().st_size:
        raise ValueError("OpenSLR README is empty")
    outputs = []
    for selection in spec["takes"]:
        name = selection["member"]
        if ("real_rirs_isotropic_noises/" not in name or re.search(r"simroom|simulated", name, re.I) or
                Path(name).name not in listing.read_text(encoding="utf-8", errors="replace")):
            raise ValueError(f"RIR must trace to the measured list: {name}")
        identifier = selection["id"]
        target = root / "originals" / "slr28" / Path(name).name
        receipt = _receipt(root, identifier)
        cached = read_json(receipt) if receipt.exists() else None
        if archive is None and not (cached and target.exists() and file_hash(target) == cached["original_sha256"]):
            archive = RangeZipReader(spec.get("url", SLR_URL))
            if archive.archive_parts != bundle["archive_parts"]:
                raise ValueError("SLR28 archive version changed after evidence acquisition")
        if archive is None:
            crc = int(cached["member_crc32"], 16)
        else:
            crc = archive.members[name].crc32
            if not target.exists() or zlib.crc32(target.read_bytes()) != crc:
                atomic_bytes(target, archive.read(name))
        audio, rate = _checked_media(target, crc)
        part, = bundle["archive_parts"]
        notice = bundle["documents"].get("NOTICE")
        asset = _asset(identifier, "OpenSLR SLR28", part["etag_or_version"], name, selection["title"],
                       selection.get("creator", _SLR_CREDIT), SLR_PAGE, part["url"], "Apache-2.0",
                       LICENSES["Apache-2.0"], {"kind": "measured_rir", "slots": ["rir"], "note": selection["note"]},
                       parts=[part], member=name, crc=crc, notice=notice["path"] if notice else None)
        outputs.append(_raw_receipt(root, asset, target, {
            "corpus": "OpenSLR SLR28", "revision": part["etag_or_version"],
            "license_url": LICENSES["Apache-2.0"], "archive": bundle, "member_path": name,
            "member_crc32": asset["member_crc32"], "measurement_provenance": selection["note"],
        }, data=audio, rate=rate))
    return outputs


def _collect(function, jobs, limit, label, rejects=None):
    outputs = []
    rejects = list(rejects or [])
    with ThreadPoolExecutor(max_workers=limit) as pool:
        pending = {pool.submit(function, job): job for job in jobs}
        for future in as_completed(pending):
            job = pending[future]
            try:
                asset = future.result()
                outputs.append(asset)
                print(f"Acquired {asset['asset_id']} ({asset['license_spdx']})", flush=True)
            except (ValueError, OSError, EOFError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
                rejects.append(f"{label} {job}: {error}")
    return outputs, rejects


def _coverage(assets):
    counts = Counter(slot for asset in assets for slot in asset["slots"])
    missing = {slot: minimum - counts[slot] for slot, minimum in MINIMUM_SLOTS.items()
               if counts[slot] < minimum}
    return dict(sorted(counts.items())), missing


def fetch_assets(source_root, curation=CURATION):
    root = Path(source_root).resolve()
    plan = read_json(curation)
    assets, failures = [], []
    jobs = {
        "FLEURS": lambda: (_fleurs(root, plan["fleurs"]), []),
        "FSD50K eval": lambda: _fsd(root, plan["fsd"]),
        "FSD50K dev": lambda: _fsd(root, plan.get("fsd_dev", []), "dev"),
        "Freesound weather": lambda: _fsd_previews(root, plan.get("fsd_previews", [])),
        "Commons": lambda: _commons(root, plan["commons"]),
        "OpenSLR": lambda: (_slr(root, plan["slr"]), []),
    }
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        pending = {pool.submit(job): name for name, job in jobs.items()}
        for future in as_completed(pending):
            name = pending[future]
            try:
                rows, errors = future.result()
                assets.extend(rows)
                failures.extend(errors)
            except Exception as error:
                failures.append(f"{name}: {error}")
    for name, (url, expected) in LEGAL_BYTES.items():
        try:
            fetch_file(url, root / "evidence/license_texts" / name, checksum=f"sha256:{expected}")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            failures.append(f"{name}: {error}")
    counts, missing = _coverage(assets)
    summary = {"recordings": len(assets), "slot_counts": counts, "missing_slots": missing,
               "failures": failures, "asset_ids": sorted(row["asset_id"] for row in assets),
               "curation_sha256": file_hash(curation)}
    write_json(root / "acquisition.json", summary)
    return summary


def _voice_groups(root, assets):
    groups = defaultdict(list)
    for asset in assets:
        if asset["corpus"] == "FLEURS" and not asset.get("counterfactual_only"):
            groups[asset["voice_group"]].append(asset)
    output = {}
    for name, takes in sorted(groups.items()):
        pitches = []
        for asset in takes:
            data, rate = decode(_local(asset["original_path"], root))
            left, right = asset["excerpt_native_samples"]
            pitches.append(f0_track(data[left:right], rate)[1])
        stats = pitch_summary(np.concatenate(pitches))
        output[name] = dict(stats, takes=len(takes), genders=sorted({take["gender"] for take in takes}))
    comparison = None
    if len(output) == 2 and all(group["voiced_frames"] for group in output.values()):
        first, second = [entry["quartiles_semitones_re_a4"] for entry in output.values()]
        overlap = max(0., min(first[2], second[2]) - max(first[0], second[0]))
        width = min(first[2] - first[0], second[2] - second[0])
        comparison = {"median_difference_semitones": abs(first[1] - second[1]),
                      "narrower_iqr_overlap": overlap / width if width else 0.}
        comparison["passes_f0"] = (comparison["median_difference_semitones"] <= 2 and
                                    comparison["narrower_iqr_overlap"] >= .5)
    return {"groups": output, "comparison": comparison,
            "official_speaker_id_available": False, "independent_equal_bandwidth_reviews": "PENDING"}


def _export_credits(base, assets, root):
    target = base / "licenses"
    target.mkdir(parents=True, exist_ok=True)
    lines = ["# RainCall source licenses and credits", "",
             "Original files and licenses are listed below. Excerpts may be edited, filtered, "
             "mixed, convolved with measured room responses, and sample-rate converted.", ""]
    for asset in assets:
        evidence = _local(asset["source_evidence"], root)
        out = target / evidence.name
        shutil.copyfile(evidence, out)
        asset["license_evidence_path"] = _rel(out, PACKAGE_ROOT)
        lines.extend([f"## {asset['title']}", "", f"- Creator — {asset['creator']}",
                      f"- Original item — [{asset['source_item_id']}]({asset['source_page_url']})",
                      f"- Original license — [{asset['license_spdx']}]({asset['license_url']})",
                      f"- Release / revision — {asset['revision']}",
                      f"- Evidence — [{out.name}](licenses/{out.name})", ""])
        if asset["corpus"] == "FLEURS":
            lines.extend([f"Excerpt — {asset['selected_text']}", ""])
        if asset.get("notice_path"):
            lines.extend([f"- NOTICE — [{asset['notice_path']}](licenses/{Path(asset['notice_path']).name})", ""])
    slr = root / "slr28"
    if any(asset["corpus"] == "OpenSLR SLR28" for asset in assets):
        for info in read_json(slr / "archive_evidence.json")["documents"].values():
            source = _local(info["path"], root)
            shutil.copyfile(source, target / source.name)
        for asset in assets:
            if asset["notice_path"]:
                asset["notice_path"] = _rel(target / Path(asset["notice_path"]).name, PACKAGE_ROOT)
        lines.extend(["OpenSLR archive documents — [LICENSE](licenses/LICENSE.txt) · "
                      "[README](licenses/README.txt) · [real RIR list](licenses/REAL_RIR_LIST.txt) · "
                      "[OpenSLR release](licenses/RELEASE.html) · [underlying Aachen MIT grant](licenses/AIR_LICENSE.txt)", ""])
    for name in ("CC0-1.0.txt", "CC-BY-4.0.txt", "Apache-2.0.txt"):
        source = root / "evidence" / "license_texts" / name
        if source.is_file():
            shutil.copyfile(source, target / name)
            lines.append(f"- [{name[:-4]}](licenses/{name})")
    atomic_bytes(base / "LICENSE_AND_CREDITS.md", ("\n".join(lines) + "\n").encode("utf-8"))


def lock_assets(source_root, out, credits=None):
    root = Path(source_root).resolve()
    target = Path(out).resolve()
    status = read_json(root / "acquisition.json")
    assets = [read_json(_receipt(root, identifier)) for identifier in status["asset_ids"]]
    if not assets:
        raise ValueError("No acquired admissible assets")
    credits = target.parent / "asset_credits" if credits is None else Path(credits).resolve()
    _export_credits(credits, assets, root)
    coverage, missing = _coverage(assets)
    corpus_files = []
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name.endswith((".zip", ".tar.gz", ".tsv", "_card.md", "_record.json",
                                                    "_imageinfo.json")):
            corpus_files.append({"path": _rel(path, root), "sha256": file_hash(path),
                                 "length": path.stat().st_size})
    lock = {"schema_version": SCHEMA_VERSION, "created_utc": now_utc(), "source_root": _rel(root, PACKAGE_ROOT),
            "assets": assets, "uses": [], "slot_counts": coverage, "missing_slots": missing,
            "source_files": corpus_files, "voice_groups": _voice_groups(root, assets),
            "credits_path": _rel(credits / "LICENSE_AND_CREDITS.md", PACKAGE_ROOT)}
    if target.exists():
        previous = read_json(target)
        if {a["asset_id"]: a["original_sha256"] for a in assets} == {
                a["asset_id"]: a["original_sha256"] for a in previous["assets"]}:
            if assets == previous["assets"] and corpus_files == previous["source_files"]:
                lock["created_utc"] = previous["created_utc"]
            validate_uses(assets, previous["uses"])
            lock["uses"] = previous["uses"]
            if "future_rain_bed_reservations" in previous:
                lock["future_rain_bed_reservations"] = previous["future_rain_bed_reservations"]
    write_json(target, lock)
    return lock


def _verify_asset(asset, root, cache):
    missing = REQUIRED_ASSET - asset.keys()
    if missing:
        raise ValueError(f"Missing asset fields {sorted(missing)}")
    path = _local(asset["original_path"], root)
    evidence = _local(asset["license_evidence_path"])
    if file_hash(evidence) != asset["license_evidence_sha256"]:
        raise ValueError("License evidence SHA-256 does not match")
    receipt = read_json(evidence)
    if any(receipt[k] != asset[k] for k in ("license_url", "corpus", "revision")):
        raise ValueError("Evidence identity or rights differ from lock")
    if asset["corpus"] == "OpenSLR SLR28":
        if (asset["license_spdx"] != "Apache-2.0" or asset["license_url"] != LICENSES["Apache-2.0"] or
                asset["recording_kind"] != "measured_rir" or
                "real_rirs_isotropic_noises/" not in asset["member_path"]):
            raise ValueError("Inadmissible RIR or license")
        for document in receipt["archive"]["documents"].values():
            original = _local(document["path"], root)
            copies = (original, evidence.parent / original.name)
            if any(file_hash(copy) != document["sha256"] for copy in copies):
                raise ValueError("OpenSLR published evidence differs from archived document")
        if asset["notice_path"]:
            _local(asset["notice_path"]).stat()
    elif canonical_license(asset["license_url"]) != asset["license_spdx"]:
        raise ValueError("Unexpected license SPDX or URL")
    if asset["corpus"] in {"FSD50K.eval", "FSD50K.dev"}:
        item = receipt["metadata_item"]
        if (item["license"] != asset["license_url"] or item["uploader"] != asset["creator"] or
                receipt["labels"]["fname"] != asset["source_item_id"] or
                receipt["member_crc32"] != asset["member_crc32"]):
            raise ValueError("FSD50K license, labels or ZIP receipt mismatch")
        corpus = asset["corpus"]
        if corpus not in cache:
            cache[corpus] = fsd_metadata(root, split=corpus.split(".")[1], offline=True)
        files, metadata, ground_truth = cache[corpus]
        if (metadata[asset["source_item_id"]] != item or
                ground_truth[asset["source_item_id"]] != receipt["labels"]):
            raise ValueError("FSD50K evidence differs from the release files")
        _assert_real(f"{item['title']} {readable_html(item['description'])}")
        if asset["recording_kind"] == "recorded_music" and (
                not receipt.get("recording_and_composition_rights") or
                receipt["recording_and_composition_rights"] != asset.get("recording_and_composition_rights")):
            raise ValueError("Missing composition and recording rights evidence")
        split = corpus.split(".")[1]
        parts = asset["archive_parts"]
        expected_parts = sorted(key for key in files if key.startswith(f"FSD50K.{split}_audio."))
        if (asset["member_path"] != f"FSD50K.{split}_audio/{asset['source_item_id']}.wav" or
                not 0 <= asset["member_disk"] < len(parts) or
                parts != receipt["archive_parts"] or
                asset["member_disk"] != receipt["member_disk"] or
                asset["member_disk_offset"] != receipt["member_disk_offset"] or
                asset["download_url"] != parts[asset["member_disk"]]["url"] or
                len(parts) != len(expected_parts)):
            raise ValueError("FSD50K archive provenance differs from the lock")
        for disk, (part, key) in enumerate(zip(parts, expected_parts)):
            if (part["disk_no"], part["url"], part["content_length"], part["upstream_version"]) != (
                    disk, fsd_url(key), files[key]["size"], files[key]["checksum"]):
                raise ValueError("FSD50K archive disk differs from the pinned release")
    elif asset["corpus"] == "Freesound":
        split = asset["catalog_split"]
        key = f"FSD50K.{split}"
        if key not in cache:
            cache[key] = fsd_metadata(root, split=split, offline=True)
        _, metadata, _ = cache[key]
        item = metadata[asset["source_item_id"]]
        page = _local(asset["upstream_page_evidence"], root)
        download, original_license = _preview_record(page.read_bytes(), asset["source_item_id"])
        if (item != receipt["metadata_item"] or item["uploader"] != asset["creator"] or
                file_hash(page) != receipt["upstream_page_sha256"] or
                download != receipt["preview_url"] or download != asset["download_url"] or
                canonical_license(item["license"]) != asset["license_spdx"] or
                original_license != asset["license_url"] or asset["channels"] != 2 or asset["native_sr"] < 44100 or
                asset["recording_kind"] != "field_ambience"):
            raise ValueError("Freesound preview, creator, stereo recording or license evidence differs")
        _assert_real(f"{item['title']} {readable_html(item['description'])}")
    elif asset["corpus"] == "Wikimedia Commons":
        info, rev, ext, creator, spdx, upstream_sha = checked_commons(receipt["imageinfo_page"])
        if (info["url"], str(rev["revid"]), creator, spdx, upstream_sha) != (
                asset["download_url"], asset["revision"], asset["creator"], asset["license_spdx"], file_hash(path, "sha1")):
            raise ValueError("Commons imageinfo, revision, attribution or SHA-1 mismatch")
        _assert_real(readable_html(ext.get("ImageDescription")))
    elif asset["corpus"] == "FLEURS":
        if REQUIRED_DIALOGUE - asset.keys() or asset["revision"] != FLEURS_COMMIT:
            raise ValueError("FLEURS metadata or revision missing")
        for label, entry in receipt["source_files"].items():
            key = entry["path"]
            if key not in cache:
                cache[key] = file_hash(_local(key, root))
            if cache[key] != entry["sha256"]:
                raise ValueError(f"FLEURS {label} hash mismatch")
        tsv = receipt["source_files"]["tsv"]
        key = "rows:" + tsv["path"]
        if key not in cache:
            cache[key] = fleurs_rows(_local(tsv["path"], root))
        tsv_row = cache[key][asset["take_id"]]
        if (asset["tsv_sha256"] != tsv["sha256"] or tsv_row != receipt["tsv_row"] or
                any(tsv_row[field] != asset[field] for field in tsv_row) or
                asset["selected_text"] not in tsv_row["raw_text"] or asset.get("official_speaker_id") is not None or
                receipt["selected_text"] != asset["selected_text"] or
                receipt["excerpt_native_samples"] != asset["excerpt_native_samples"]):
            raise ValueError("Dialogue TSV, transcript or identity mismatch")
    elif asset["corpus"] != "OpenSLR SLR28":
        raise ValueError(f"Unknown source corpus {asset['corpus']}")
    if not all(_HEX_SHA256.fullmatch(asset[k]) for k in ("original_sha256", "decoded_pcm_sha256")):
        raise ValueError("Malformed SHA-256")
    if file_hash(path) != asset["original_sha256"]:
        raise ValueError("Original audio SHA-256 does not match")
    count = asset["member_crc32"]
    if asset["archive_parts"] and (not count or not asset["member_path"]):
        raise ValueError("Missing archive member path or CRC32")
    if count is not None and zlib.crc32(path.read_bytes()) != int(count, 16):
        raise ValueError("Original member CRC32 does not match")
    cached = asset.get("decoded_cache")
    if cached:
        file = _local(cached["path"], root)
        if cached != receipt.get("decoded_cache") or file_hash(file) != cached["sha256"] or cached["format"] != "NPY-f64le":
            raise ValueError("Decoded offline cache differs from its receipt")
        data = np.load(file, mmap_mode="r", allow_pickle=False)
        if data.dtype != "<f8" or data.shape != (asset["frames"], asset["channels"]):
            raise ValueError("Invalid decoded offline cache shape or dtype")
        info = len(data), asset["native_sr"], data.shape[1], pcm_hash(data)
    else:
        info = inspect_file(path)
    if info != (asset["frames"], asset["native_sr"], asset["channels"], asset["decoded_pcm_sha256"]):
        raise ValueError("Native audio format/length/PCM hash mismatch")


def verify_licenses(lock_path):
    lock = read_json(lock_path)
    if lock.get("schema_version") != SCHEMA_VERSION or not lock.get("assets"):
        raise ValueError("Missing assets or incompatible lock schema")
    root = _local(lock["source_root"])
    validate_uses(lock["assets"], lock["uses"], {
        use["output_id"]: FILE_SECONDS.get(use["output_id"], PILOT_SECONDS) * 48000 for use in lock["uses"]})
    counts, missing = _coverage(lock["assets"])
    failures, seen_ids, seen_pcm, cache = {}, set(), set(), {}
    for item in lock["source_files"]:
        try:
            path = _local(item["path"], root)
            if path.stat().st_size != item["length"] or file_hash(path) != item["sha256"]:
                raise ValueError("File length or SHA-256 does not match")
            cache[item["path"]] = item["sha256"]
        except (OSError, ValueError) as error:
            failures[item["path"]] = str(error)
    for asset in lock["assets"]:
        identifier = asset.get("asset_id", "<missing ID>")
        try:
            _verify_asset(asset, root, cache)
            if identifier in seen_ids or asset["decoded_pcm_sha256"] in seen_pcm:
                raise ValueError("Duplicate asset ID or identical decoded PCM")
            seen_ids.add(identifier)
            seen_pcm.add(asset["decoded_pcm_sha256"])
        except (ValueError, OSError, KeyError, TypeError) as error:
            failures[identifier] = str(error)
    total = len(lock["assets"])
    failed_assets = sum(row["asset_id"] in failures for row in lock["assets"])
    return {"status": "PASS" if not failures else "FAIL", "total": total,
            "verified": total - failed_assets, "failures": failures,
            "coverage_status": "PASS" if not missing else "INCOMPLETE", "missing_slots": missing,
            "slot_counts": counts, "licenses": dict(Counter(asset["license_spdx"] for asset in lock["assets"])),
            "corpora": dict(Counter(asset["corpus"] for asset in lock["assets"]))}
