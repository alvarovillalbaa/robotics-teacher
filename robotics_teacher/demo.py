"""Wholly synthetic, deterministic corpus. No network, credentials or hardware."""
import io
from pathlib import Path
import struct
import wave
import zlib

from .common import digest, encode


def _png():
    def block(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return (b"\x89PNG\r\n\x1a\n" +
            block(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)) +
            block(b"IDAT", zlib.compress(b"\x00\xff\x00\x00")) + block(b"IEND", b""))


def _wav():
    raw = io.BytesIO()
    with wave.open(raw, "wb") as target:
        target.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        target.writeframes(b"\x00\x00" * 8000)
    return raw.getvalue()


def demo(path):
    root = Path(path)
    root.mkdir(exist_ok=False, parents=True)
    entries = []

    def store(name, raw):
        (root / name).write_bytes(raw)
        return {"path": name, "sha256": digest(raw)}

    def add(name, kind, value, methods, *, split="train", group=None, **options):
        record = name.split(".")[0]
        if isinstance(value, str):
            value = value.encode()
        elif not isinstance(value, bytes):
            value = encode(value)
        entries.append(dict(id=record, kind=kind, source_uri="synthetic:" + record,
                            group=group or record, split=split, methods=methods.split(),
                            license="authored", consent=True, origin="synthetic", **store(name, value), **options))

    add("bench.md", "text", "The synthetic bench has three slots. Slot A contains a magnet.",
        "causal continuation")
    add("counter.py", "code", "def advance(position):\n    return position + 1\n",
        "causal continuation")
    add("parts.csv", "csv", "part,slot\nmagnet,A\nlever,B\n", "causal", split="validation")
    add("reading.csv", "signals", "t,x,y\n0,0,2\n0.1,1,3\n0.2,2,4\n0.3,4,8\n",
        "forecast", context=3, horizon=1)
    add("red.png", "image", _png(), "media alignment visual_sft", annotations={
        "caption": "A red pixel.", "question": "What color is the pixel?", "answer": "Red."})
    add("silence.wav", "audio", _wav(), "media temporal_alignment", split="test",
        annotations={"intervals": [{"start_s": 0.1, "stop_s": 0.8, "text": "silence"}]})
    add("note.json", "wearable", {
        "id": "test-event-1", "source": "simulator", "kind": "snapshot",
        "occurredAt": "2027-01-01T12:00:00Z", "asset": "frame.raw",
        "text": "Captura de prueba en el banco.",
        "metadata": {"private_note": "not exported"},
    }, "media alignment", attachment={**store("frame.raw", b"\x00\xff"), "kind": "binary"})
    add("trace.json", "chat", {"messages": [
        {"role": "user", "content": "Read the counter."},
        {"role": "assistant", "tool": "read", "content": '{"channel": 1}'},
        {"role": "tool", "name": "read", "content": "3"},
        {"role": "assistant", "content": "The counter reads 3."},
    ]}, "sft")
    add("choice.json", "preference", {
        "prompt": "The number cannot be read. What should I do?",
        "chosen": "Ask for a clearer view.", "rejected": "Guess the number."
    }, "dpo")
    add("motion.json", "episode", {"steps": [
        {"t": 0, "observation": [0], "action": [1], "next_observation": [1], "reward": 0, "done": False},
        {"t": 1, "observation": [1], "action": [2], "next_observation": [3], "reward": 1, "done": True}
    ]}, "behavior_cloning offline_rl")
    data = {"schema": "robotics-teacher/release-v1", "approved_licenses": ["authored"], "sources": entries}
    (root / "release.json").write_bytes(encode(data))
    return {"sources": len(entries), "release": str(root / "release.json")}


def synthetic_pdf(text="Synthetic guide. Check the paper hinge before assembly."):
    """Build one uncompressed selectable page for a local extraction test."""
    if not text.isascii() or not all(c.isalnum() or c in ". " for c in text):
        raise ValueError("use simple ASCII test text")
    content = f"BT /F1 11 Tf 30 180 Td ({text}) Tj ET\n".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 480 240] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"endstream",
    ]
    doc, xref = b"%PDF-1.4\n", b"xref\n0 6\n0000000000 65535 f \n"
    for i, obj in enumerate(objects, 1):
        xref += f"{len(doc):010d} 00000 n \n".encode()
        doc += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    return doc + xref + b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n" + str(len(doc)).encode() + b"\n%%EOF\n"
