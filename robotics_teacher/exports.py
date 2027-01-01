"""Explicit, single-file handoff from Memory or Workbench to a review directory."""
import base64
from datetime import datetime
import re
import shutil
import tempfile
from pathlib import Path

from .contracts import ORIGINS
from .common import decode, digest, encode, finite, identifier, require, string


FORMATS = {
    "image/jpeg": "jpg", "image/png": "png", "image/webp": "webp",
    "audio/webm": "webm", "audio/mp4": "m4a", "audio/ogg": "ogg",
    "audio/aac": "aac", "audio/x-m4a": "m4a",
    "audio/mpeg": "mp3", "audio/wav": "wav", "audio/x-wav": "wav",
}


def _attachment(value, field):
    head, sep, body = string(value, field, 64 * 1024**2).partition(",")
    require(sep and re.fullmatch(r'data:[a-z0-9/-]+(?:;\s*codecs=[a-zA-Z0-9_.\-" ]+)?;base64', head),
            "expected embedded media data URL")
    mime = head[5:].split(";")[0]
    media = "image" if field in ("photo", "photoAfter") else "audio"
    require(mime in FORMATS and mime.startswith(media + "/"), "unsupported attachment type")
    raw = base64.b64decode(body, validate=True)
    require(raw, "empty attachment")
    return media, FORMATS[mime], raw


def _entries(payload):
    schema = payload.get("schema")
    if schema == "memory/v1":
        entry = payload.get("record")
        require(type(entry) is dict, "expected a memory record")
        string(entry.get("text"), "memory text")
        string(entry.get("id"), "memory id")
        yield "record", entry, "text", "occurredAt", "/record"
    elif schema == "workbench.v1":
        book = payload.get("book")
        require(type(book) is dict and type(book.get("steps")) is dict
                and type(book.get("parts")) is list, "expected a Workbench book")
        for key, attempts in sorted(book["steps"].items()):
            require(re.fullmatch(r"[0-9]{1,6}", key) and type(attempts) is list, "invalid step")
            for number, item in enumerate(attempts):
                require(type(item) is dict and item.get("status") in ("ok", "unknown"), "invalid status")
                yield f"step-{key}-{number}", item, "note", "at", f"/book/steps/{key}/{number}"
        for number, item in enumerate(book["parts"]):
            require(type(item) is dict, "invalid part")
            yield f"part-{number}", item, "note", "at", f"/book/parts/{number}"
    else:
        raise ValueError("expected memory/v1 or workbench.v1")


def adapt(source, destination, *, consent, license, group, include_media=False, origin="unspecified"):
    """Create review inputs only. Never read a browser database or run training."""
    require(consent is True, "explicit --consent required")
    require(type(include_media) is bool, "invalid attachment selection")
    require(origin in ORIGINS, "invalid origin category")
    identifier(license, "license")
    require(license.lower() not in ("unknown", "none", "unlicensed"), "invalid license")
    identifier(group, "group")
    path, dest = Path(source), Path(destination)
    require(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= 64 * 1024**2,
            "expected one local JSON export up to 64 MiB")
    require(not dest.exists() and not dest.is_symlink(), "destination exists")
    raw = path.read_bytes()
    payload = decode(raw)
    require(type(payload) is dict, "expected a JSON export")
    fingerprint = digest(raw)
    label = payload.get("schema")
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".review-"))
    sources = []
    skipped = 0

    def store(name, content):
        (stage / name).write_bytes(content)
        return {"path": name, "sha256": digest(content)}

    def declare(key, kind, value, methods, **extras):
        sources.append({"id": key, "kind": kind, "methods": methods, "group": group,
                        "consent": True, "license": license, "origin": origin, "parent_sha256": fingerprint,
                        "source_uri": f"{label}:{fingerprint}#{pointer}",
                        **store(key + ".json", encode(value)), **extras})

    try:
        for slot, item, note_key, date_key, pointer in _entries(payload):
            stamp = string(item.get(date_key), "event time")
            when = datetime.fromisoformat(stamp)
            require(when.tzinfo is not None and when.utcoffset().total_seconds() == 0,
                    "expected UTC event time")
            text = item.get(note_key)
            require(text is None or isinstance(text, str), "invalid observation")
            note = text if text and text.strip() else None
            prefix = fingerprint[:16] + "-" + slot
            corrections = item.get("corrections", []) if slot.startswith("part-") else []
            require(type(corrections) is list and all(type(c) is dict for c in corrections),
                    "invalid correction history")
            if corrections:
                # A superseded observation is not a label for either image.
                revisions = [string(c.get("note"), "correction", 12000) for c in corrections]
                declare(prefix + "-history", "json", {"original": note, "corrections": revisions}, ["causal"])
                note = None
            emitted = False
            fields = ("photo", "audio") if label == "memory/v1" else ("photo", "photoAfter")
            for field in fields:
                if not item.get(field):
                    continue
                if not include_media:
                    skipped += 1
                    continue
                media, ext, data = _attachment(item[field], field)
                key = prefix + "-" + field
                ref = {"kind": media, **store(key + "." + ext, data)}
                event = {"id": key, "kind": field, "occurredAt": stamp, "source": label,
                         "asset": ref["path"]}
                methods = ["media"]
                if note:
                    event["text"] = note
                    methods.append("alignment")
                    if not emitted:
                        methods.append("causal")
                declare(key, "wearable", event, methods, attachment=ref)
                emitted = True
            if note and not emitted:
                declare(prefix, "wearable", {"id": prefix, "source": label,
                        "kind": "note", "occurredAt": stamp, "text": note}, ["causal"])
            if slot.startswith("step-") and item.get("reading") is not None:
                reading = item["reading"]
                require(type(reading) is dict and finite(reading.get("value"))
                        and type(reading.get("pass")) is bool, "invalid measurement")
                clean = {"value": reading["value"], "unit": string(reading.get("unit"), "unit", 32),
                         "pass": reading["pass"]}
                declare(prefix + "-reading", "json",
                        {"reading": clean, "status": item["status"]}, ["causal"])
        require(sources, "no eligible observations. Check notes or explicit media selection")
        store("release.json", encode({"schema": "robotics-teacher/release-v1",
                                     "approved_licenses": [license], "sources": sources}))
        require(not dest.exists() and not dest.is_symlink(), "destination exists")
        stage.rename(dest)
        return {"sources": len(sources), "attachments_excluded": skipped,
                "release": str(dest / "release.json"), "export_sha256": fingerprint}
    finally:
        if stage.exists():
            shutil.rmtree(stage)
