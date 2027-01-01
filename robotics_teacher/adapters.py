"""Reduce explicitly released inputs to self-contained candidate examples.

Adapters are ordinary Python functions. A manifest cannot import or run code.
"""
import csv
from datetime import datetime
import io
import mimetypes
import struct
import wave
import zipfile
from xml.etree import ElementTree

from .common import decode, digest, encode, finite, require, string


def chunks(text):
    """Preserve UTF-8 characters and source offsets. Prefer line boundaries."""
    start = 0
    while start < len(text):
        end = start + len(text[start:start + 4096].encode()[:4096].decode(errors="ignore"))
        if end < len(text):
            line_end = text.rfind("\n", start, end)
            if line_end > start:
                end = line_end + 1
        if text[start:end].strip():
            yield start, text[start:end]
        start = end


def documents(kind, raw):
    if kind == "pdf":
        from .pdf import pages
        yield from pages(raw)
    elif kind == "toml":
        import tomllib
        require(len(raw) <= 2 * 1024**2, "TOML exceeds 2 MiB")
        document = tomllib.loads(raw.decode("utf-8"))
        require(document, "empty TOML document")
        yield encode(document).decode().rstrip("\n")
    elif kind in ("text", "code"):
        yield string(raw.decode("utf-8-sig"), kind)
    elif kind == "docx":
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            part = archive.getinfo("word/document.xml")
            require(part.file_size <= 8 * 1024**2, "DOCX XML too large")
            xml = archive.read(part)
            require(b"<!DOCTYPE" not in xml.upper(), "no DTD in DOCX")
            tree = ElementTree.fromstring(xml)
            ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
            yield string("\n".join("".join(t.text or "" for t in p.iter(ns + "t"))
                                   for p in tree.iter(ns + "p")), "docx paragraphs")
    elif kind in ("csv", "tsv"):
        rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""),
                          delimiter="," if kind == "csv" else "\t", strict=True)
        header = next(rows, [])
        require(header and all(x.strip() for x in header) and len(set(header)) == len(header),
                "invalid tabular header")
        for row in rows:
            require(len(header) == len(row), "mismatched tabular row")
            yield encode(dict(zip(header, row))).decode().rstrip("\n")
    else:
        items = [decode(raw)] if kind == "json" else (decode(line) for line in raw.splitlines())
        for obj in items:
            yield encode(obj).decode().rstrip("\n")


def text_rows(content):
    for index, text in enumerate(content):
        for offset, chunk in chunks(string(text, "document")):
            anchor = {"document": index, "offset": offset}
            yield "causal", {"text": chunk, **anchor}
            # Two observed spans. No generated question, answer or label.
            if len(chunk) >= 16:
                cut = len(chunk) // 2
                if chunk[:cut].strip() and chunk[cut:].strip():
                    yield "continuation", {"prompt": chunk[:cut], "completion": chunk[cut:], **anchor}


def inspect_media(raw, name, kind):
    """Recognize common headers. This is format routing, not codec validation."""
    mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
    result = {"sha256": digest(raw), "size": len(raw), "modality": kind, "mime": mime}
    if kind == "image" and raw.startswith(b"\x89PNG\r\n\x1a\n"):
        require(raw[12:16] == b"IHDR" and len(raw) >= 24, "invalid PNG header")
        w, h = struct.unpack(">II", raw[16:24])
        require(w > 0 and h > 0, "invalid dimensions")
        result.update(width=w, height=h, mime="image/png")
    elif kind == "audio" and raw[:4] == b"RIFF":
        with wave.open(io.BytesIO(raw)) as reader:
            result.update(sample_rate=reader.getframerate(), channels=reader.getnchannels(),
                          samples=reader.getnframes(), mime="audio/wav")
    elif kind == "video" and raw[4:8] == b"ftyp":
        result.update(container="iso-bmff")
    return result


def media_rows(asset, notes):
    yield "media", {"asset": asset}
    for field in ("caption", "transcript"):
        if field in notes:
            text = string(notes[field], field)
            yield "alignment", {"asset": asset, "text": text, "target_type": field}
    if "question" in notes or "answer" in notes:
        yield "visual_sft", {"asset": asset, "messages": [
            {"role": "user", "content": string(notes.get("question"), "question")},
            {"role": "assistant", "content": string(notes.get("answer"), "answer")},
        ]}


def wearable(event, asset):
    require(isinstance(event, dict), "expected wearable event")
    for field in ("id", "source", "kind", "occurredAt"):
        string(event.get(field), field)
    stamp = datetime.fromisoformat(event["occurredAt"])
    require(stamp.tzinfo is not None and stamp.utcoffset().total_seconds() == 0,
            "event must carry UTC timestamp")
    require(isinstance(event.get("metadata", {}), dict), "invalid metadata")
    # Discard metadata, precise times and locations. Keep only the approved payload.
    if "text" in event:
        yield from text_rows([string(event["text"], "event text")])
    if "asset" in event:
        require(asset is not None, "wearable asset needs an explicit pin")
        yield "media", {"asset": asset}
        if "text" in event:
            yield "alignment", {"asset": asset, "text": event["text"], "target_type": "event_note"}
    else:
        require(asset is None and "text" in event, "event missing matching asset or text")


def chat(example):
    messages = example.get("messages")
    require(type(messages) is list and len(messages) >= 2, "expected chat transcript")
    previous = None
    for message in messages:
        require(type(message) is dict, "invalid chat entry")
        role = message.get("role")
        fields = {"role", "content"}
        if role == "assistant" and "tool" in message:
            fields.add("tool")
            string(message["tool"], "tool")
        if role == "tool":
            fields.add("name")
        require(message.keys() == fields, "invalid chat fields")
        string(message.get("content"), "message content")
        valid = {None: ("system", "user"), "system": ("user",), "user": ("assistant",),
                 "assistant": ("user", "tool"), "tool": ("assistant",)}
        require(role in valid[previous], "message roles out of order")
        if role == "tool":
            require(string(message.get("name"), "tool name") == prior.get("tool"),
                    "tool observation without matching action")
        if previous == "assistant" and "tool" in prior:
            require(role == "tool", "missing tool result")
        prior, previous = message, role
    require(previous == "assistant" and "tool" not in prior, "missing final assistant")
    yield "sft", {"messages": messages}


def preference(example):
    result = {k: string(example.get(k), k) for k in ("prompt", "chosen", "rejected")}
    require(result["chosen"].strip() != result["rejected"].strip(), "identical preference pair")
    yield "dpo", result


def episode(example):
    steps = example.get("steps")
    require(type(steps) is list and steps, "expected steps")
    clock = -1
    rewards = []
    for i, step in enumerate(steps):
        require(type(step) is dict and finite(step.get("t")) and step["t"] > clock,
                "time must increase strictly from a nonnegative value")
        require(step["t"] >= 0 and step.get("done") is (i == len(steps) - 1),
                "expected terminal flag on last step only")
        for key in ("observation", "action", "next_observation"):
            require(step.get(key) is not None, f"missing {key}")
        if i:
            require(encode(steps[i - 1]["next_observation"]) == encode(step["observation"]),
                    "discontinuous episode")
        if "reward" in step:
            require(finite(step["reward"]), "invalid reward")
            rewards.append(step["reward"])
        clock = step["t"]
    require(len(rewards) in (0, len(steps)), "partial rewards")
    for i, step in enumerate(steps):
        yield "behavior_cloning", {"step": i, "observation": step["observation"],
                                    "action": step["action"], "t": step["t"]}
        if rewards:
            yield "offline_rl", {"step": i, **{k: step[k] for k in (
                "t", "observation", "action", "next_observation", "reward", "done")}}


def window_size(spec):
    width, horizon = spec.get("context"), spec.get("horizon")
    require(type(width) is int and type(horizon) is int and width > 0 and horizon > 0
            and width + horizon <= 65536, "expected positive context and horizon up to 65536 combined")
    return width, horizon


def signals(raw, spec):
    """Fixed non-overlapping context windows. Targets always come from later samples."""
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    names = next(reader, [])
    require(len(names) > 1 and names[0] == "t" and all(c.strip() for c in names)
            and len(set(names)) == len(names), "expected t,channel1,...")
    width, horizon = window_size(spec)
    values, last = [], None
    for row in reader:
        require(len(row) == len(names), "bad signal width")
        sample = list(map(float, row))
        require(all(finite(v) for v in sample) and (last is None or sample[0] > last),
                "bad timestamp or non-finite signal")
        values.append(sample)
        last = sample[0]
        if len(values) == width + horizon:
            yield "forecast", {"columns": names, "context": values[:width],
                               "target": values[width:]}
            values = []


def intervals(raw, asset):
    """Preserve externally supplied alignment labels and half-open time ranges."""
    require(asset["modality"] in ("audio", "video"), "intervals require audio/video")
    require(type(raw) is list and raw, "expected intervals")
    for segment in raw:
        require(isinstance(segment, dict), "invalid interval")
        start, stop = segment.get("start_s"), segment.get("stop_s")
        require(finite(start) and finite(stop) and 0 <= start < stop, "invalid time bounds")
        if "samples" in asset:
            require(stop <= asset["samples"] / asset["sample_rate"], "interval past WAV")
        yield "temporal_alignment", {"asset": asset, "start_s": start, "stop_s": stop,
                                     "text": string(segment.get("text"), "interval text")}
