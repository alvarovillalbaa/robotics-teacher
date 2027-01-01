import base64
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from robotics_teacher import adapt, build, samples
from robotics_teacher.common import digest, encode
from robotics_teacher.demo import _png, _wav


AT = "2027-01-01T10:00:00.000Z"
NOTE = "Pieza de prueba en el banco."


def media(kind, raw):
    return f"data:{kind};base64," + base64.b64encode(raw).decode()


class ExportTests(unittest.TestCase):
    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.root = Path(area.name)
        self.export = self.root / "sample.json"
        self.review = self.root / "review"
        self.bundle = self.root / "bundle"
        self.memory = {"schema": "memory/v1", "record": {
            "id": "test-e1", "text": NOTE, "occurredAt": AT,
            "place": "omit-me", "tags": "omit-me", "vector": ["omit-me"],
            "photo": media("image/png", _png()), "audio": media("audio/wav", _wav())}}
        self.export.write_bytes(encode(self.memory))

    def adapt(self, **kw):
        return adapt(self.export, self.review, consent=True, group="test", license="authored", **kw)

    def test_explicit_scope(self):
        with self.assertRaisesRegex(ValueError, "consent"):
            adapt(self.export, self.review, consent=False, license="authored", group="test")
        for flag in ("--consent", "--license", "--group"):
            args = ["--consent", "--license=authored", "--group=test"]
            result = subprocess.run([sys.executable, "-B", "-m", "robotics_teacher", "adapt",
                                     self.export, self.review, *(a for a in args if not a.startswith(flag))],
                                    capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(flag.encode(), result.stderr)
        self.assertFalse(self.review.exists())

    def test_memory_text_cli(self):
        subprocess.run([sys.executable, "-B", "-m", "robotics_teacher", "adapt", self.export,
                        self.review, "--consent", "--license", "authored", "--group", "test"],
                       capture_output=True, check=True)
        build(self.review / "release.json", self.bundle)
        self.assertEqual(next(samples(self.bundle, "causal", split=self.split()))["text"], NOTE)
        self.assertFalse((self.bundle / "assets").exists())
        self.assertIn(digest(self.export.read_bytes()), (self.bundle / "index.json").read_text())
        for folder in (self.review, self.bundle):
            for f in folder.rglob("*"):
                if f.is_file():
                    self.assertNotIn(b"omit-me", f.read_bytes())

    def split(self):
        from json import loads
        index = loads((self.bundle / "index.json").read_bytes())
        splits = {entry["split"] for entry in index["sources"].values()}
        self.assertEqual(len(splits), 1)
        return splits.pop()

    def test_photo_and_audio_kept_once(self):
        self.adapt(include_media=True)
        build(self.review / "release.json", self.bundle)
        split = self.split()
        self.assertEqual(len(list(samples(self.bundle, "causal", split=split))), 1)
        records = list(samples(self.bundle, "alignment", split=split))
        self.assertEqual([x["target_type"] for x in records], ["event_note", "event_note"])
        self.assertEqual({(self.bundle / r["asset"]["path"]).read_bytes() for r in records},
                         {_wav(), _png()})

    def test_bad_embedded_data(self):
        for invalid in ("https://example.invalid/a.wav", "data:image/jpeg;base64,YQ==",
                        "data:audio/webm;base64,-----"):
            self.memory["record"]["audio"] = invalid
            self.export.write_bytes(encode(self.memory))
            with self.assertRaises(ValueError):
                self.adapt(include_media=True)
            self.assertFalse(self.review.exists())
            self.assertFalse(list(self.root.glob(".review-*")))

    def test_workbench(self):
        self.export.write_bytes(encode({
            "schema": "workbench.v1", "project": "camera", "instructions": ["omit-me"],
            "book": {"draft": {"note": "omit-me"}, "steps": {"0": [
                {"note": "Measured", "status": "unknown", "at": AT,
                 "reading": {"unit": "mm", "pass": False, "value": 44}}]},
                "parts": [{"at": AT, "note": NOTE, "photo": media("image/png", _png())}]}}))
        self.adapt(include_media=True)
        build(self.review / "release.json", self.bundle)
        rows = [r["text"] for r in samples(self.bundle, "causal", split=self.split())]
        self.assertIn(NOTE, rows)
        self.assertIn("Measured", rows)
        self.assertIn('"status":"unknown"', "".join(rows))
        self.assertNotIn("omit-me", "".join(rows))
        self.assertEqual(next(samples(self.bundle, "alignment", split=self.split()))["text"], NOTE)
