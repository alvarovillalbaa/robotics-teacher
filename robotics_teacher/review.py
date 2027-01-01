"""Private release preview and lineage probes. No manifest imports or network access."""
from collections import Counter
import csv
from pathlib import Path
import tempfile
import wave
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from .common import decode, local, pinned, require
from .compiler import _compile, build, read_manifest, verify
from .splits import frames

ADMISSION_ERRORS = (ValueError, KeyError, TypeError, OSError, EOFError, OverflowError,
                    csv.Error, BadZipFile, ParseError, wave.Error, RuntimeError)


def _summary(sources, rows, rejected):
    modalities, needs_decoder = Counter(), []
    for key, entry in sources.items():
        if entry.get("decoded") is False or entry.get("attachment_kind") or "frames" in entry:
            needs_decoder.append(key)
        modalities[entry["kind"]] += 1
        if entry.get("attachment_kind"):
            modalities[entry["attachment_kind"]] += 1
    return {
        "ok": not rejected,
        "accepted": len(sources),
        "decoded": sum(s.get("decoded") is True for s in sources.values()),
        "modalities": dict(modalities),
        "requires_media_decoder": needs_decoder,
        "licenses": dict(Counter(s["license"] for s in sources.values())),
        "splits": dict(Counter(s["split"] for s in sources.values())),
        "origins": dict(Counter(s.get("origin", "unspecified") for s in sources.values())),
        "sources": sources, "rows": rows, "rejected": rejected,
    }


def _diagnose(manifest, cfg, pin, error):
    """Report each independent rejection, never publish a partially valid release."""
    failures, admitted, rows = [], {}, Counter()
    for source in cfg["sources"]:
        name = source["id"]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                selected = {**cfg, "sources": [source]}
                index = _compile(manifest, Path(tmp), {}, config=(selected, pin))
                admitted.update(index["sources"])
                rows.update(index["rows"])
        except ADMISSION_ERRORS as exc:
            failures.append({"source_id": name, "reason": str(exc)})
    failures.append({"release": "blocked", "reason": str(error)})
    return _summary(admitted, dict(rows), failures)


def _sample(root, table, row, index, manifest):
    require(table in index["rows"] and 0 <= row < index["rows"][table], "unknown table or row")
    with local(root, table).open("rb") as stream:
        item = next(decode(line) for n, line in enumerate(stream) if n == row)
    entry = index["sources"][item["source_id"]]
    result = {"table": table, "row": item, "source": entry}
    if manifest:
        cfg, pin = read_manifest(Path(manifest))
        require(pin == index["release_sha256"], "manifest differs from bundle")
        source = next((s for s in cfg["sources"] if s["id"] == item["source_id"]), None)
        require(source and source["sha256"] == entry["sha256"], "source missing or different")
        raw = pinned(Path(manifest).parent, source)
        anchor = {"path": source["path"], "sha256": source["sha256"]}
        if source["kind"] == "wearable":
            event = decode(raw)
            anchor.update(event_id=event["id"], event_kind=event["kind"])
            if "asset" in item:
                pinned(Path(manifest).parent, source["attachment"])
                anchor["attachment"] = source["attachment"]["path"]
        if "source_row" in item:
            anchor["record"] = item["source_row"]
        if "step" in item:
            anchor["pointer"] = f"/steps/{item['step']}"
            referenced = {}
            for frame in frames(item):
                alias = frame["id"]
                ref = source["frames"][alias]
                require(ref["sha256"] == frame["sha256"], "episode frame differs from manifest")
                if alias not in referenced:
                    pinned(Path(manifest).parent, ref)
                    referenced[alias] = ref["path"]
            if referenced:
                anchor["frames"] = referenced
        if "document" in item:
            anchor.update(document=item["document"], offset=item["offset"])
        if source["kind"] == "timeline":
            anchor["pointer"] = (f"/samples/{item['start_sample']}" if "start_sample" in item
                                 else f"/events/{item['document']}")
        result["original"] = anchor
    return result


def inspect(path, *, table=None, row=0, manifest=None, expected_sha256=None):
    """Accept an existing bundle or compile a preview under a temporary directory."""
    path = Path(path)
    if path.is_file():
        cfg, pin = read_manifest(path)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "preview"
            try:
                build(path, root)
            except ADMISSION_ERRORS as error:
                return _diagnose(path, cfg, pin, error)
            return inspect(root, table=table, row=row, manifest=path, expected_sha256=expected_sha256)
    result = verify(path, expected_sha256)
    index = decode(local(path, "index.json").read_bytes())
    summary = _summary(index["sources"], result["rows"], [])
    summary["index_sha256"] = result["index_sha256"]
    if table is not None:
        summary["sample"] = _sample(path, table, row, index, manifest)
    return summary
