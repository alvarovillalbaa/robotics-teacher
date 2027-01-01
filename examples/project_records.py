"""Build a synthetic training file from an ordinary support CSV and verify the projection."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from robotics_teacher import build, export_chat, inspect
from robotics_teacher.common import digest, encode


def example(root):
    root = Path(root)
    csv = b"question,answer,internal\nHow many filters?,Two.,omit-me\nWhich paper?,A4.,omit-me\n"
    (root / "faq.csv").write_bytes(csv)
    source = {
        "id": "faq", "path": "faq.csv", "kind": "records", "sha256": digest(csv),
        "group": "desk", "source_uri": "synthetic:faq", "split": "train", "origin": "synthetic",
        "license": "authored", "consent": True, "methods": ["sft"],
        "projection": {"schema": "robotics-teacher/projection-v1", "format": "csv",
                       "fields": {"sft": {"question": "question", "answer": "answer"}}},
    }
    manifest = root / "release.json"
    manifest.write_bytes(encode({"schema": "robotics-teacher/release-v1",
                                "approved_licenses": ["authored"], "sources": [source]}))
    preview = inspect(manifest, table="train/posttraining/sft.jsonl", row=1)
    build(manifest, root / "bundle")
    report = export_chat(root / "bundle", root / "chat.jsonl", expected_index=preview["index_sha256"])
    return {"second_example": preview["sample"], "projection": report}


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        print(json.dumps(example(temp), indent=2))
