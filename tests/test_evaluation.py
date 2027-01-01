"""Independent, non-device evaluation and release-to-release checks."""
from pathlib import Path
import tempfile
import unittest

from robotics_teacher import build
from robotics_teacher.common import decode, digest, encode
from robotics_teacher.evaluation import evaluate
from robotics_teacher.tour import tour
from robotics_teacher.versions import compare


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.root = Path(area.name)

    def test_seed_only_changes_heldout_sites(self):
        first = evaluate(self.root / "first")
        second = evaluate(self.root / "second", test_seed=11)
        self.assertEqual(first["weights_sha256"], second["weights_sha256"])
        self.assertEqual(first["validation_mae_kw"], second["validation_mae_kw"])
        self.assertNotEqual(first["test"], second["test"])
        delta = compare(self.root / "first/bundle", self.root / "second/bundle")
        self.assertTrue(delta["ok"])
        self.assertFalse(delta["changed"])
        self.assertEqual(len(delta["added"]), 8)
        self.assertTrue(all(k.startswith("test-") for k in delta["added"] + delta["removed"]))

    def test_replay_and_strong_baseline(self):
        report = evaluate(self.root / "run")
        self.assertEqual(report, evaluate())
        self.assertEqual(report["test_targets"], 384)
        self.assertEqual(report["sites"], {"train": 30, "validation": 6, "test": 8})
        self.assertLess(report["test"]["ridge"]["mae_kw"], report["test"]["same_hour_yesterday"]["mae_kw"])
        raw = self.root / "run/bundle/test/midtraining/forecast.jsonl"
        rows = [decode(line) for line in raw.read_bytes().splitlines()]
        self.assertEqual(len({r["source_id"] for r in rows}), 8)
        for row in rows:
            self.assertEqual(len(row["context"]), 24)
            self.assertEqual(len(row["target"]), 4)
            self.assertTrue(row["context"][-1][0] < row["target"][0][0])
        daily = sum(abs(a[1]-b[1]) for r in rows for a, b in zip(r["context"][:4], r["target"])) / 384
        self.assertAlmostEqual(daily, report["test"]["same_hour_yesterday"]["mae_kw"])

    def test_no_overwrites_or_invalid_seed(self):
        with self.assertRaises(FileExistsError):
            evaluate(self.root)
        with self.assertRaises(ValueError):
            evaluate(test_seed=-1)

    def test_tour_navigation(self):
        choices = iter(["1", "99", "1", "1", "0", "2", "bench", "3", "12", "4", "q"])
        lines = []
        tour(lambda prompt: next(choices), lines.append)
        text = "\n".join(lines)
        for value in ("Choose a listed number", "original", "Release blocked", "bench",
                      "ridge", "same_hour_yesterday", "silence.wav"):
            self.assertIn(value, text)

    def test_partition_drift_after_relabel(self):
        def release(key, text, split):
            source = self.root / (key+".txt")
            source.write_bytes(text)
            declaration = dict(id=key, path=source.name, kind="text", source_uri="local:"+key,
                               group=key, split=split, methods=["causal"], consent=True,
                               origin="synthetic", license="authored", sha256=digest(text))
            manifest = self.root / (key+".json")
            manifest.write_bytes(encode({"schema": "robotics-teacher/release-v1",
                                         "approved_licenses": ["authored"], "sources": [declaration]}))
            build(manifest, self.root / key)
            return self.root / key
        a = release("original", b" A synthetic   record ", "test")
        b = release("renamed", b"a SYNTHETIC record", "train")
        self.assertEqual(compare(a, b)["partition_drift"], [
            {"from": "test", "to": "train", "old_id": "original", "new_id": "renamed", "match": "text"}])
        self.assertFalse(compare(a, b)["ok"])
        with self.assertRaisesRegex(ValueError, "index pin"):
            compare(a, b, current_pin="0"*64)
