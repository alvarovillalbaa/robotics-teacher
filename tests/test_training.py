"""Trainer projections, masking and genuinely held-out synthetic evaluation."""
from pathlib import Path
import tempfile
import unittest

from robotics_teacher import build
from robotics_teacher.common import decode, digest, encode
from robotics_teacher.showcase import _mask, showcase, sources
from robotics_teacher.training import export_svm, read_svm


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bundle = self.root / "bundle"
        self.path = self.root / "samples.svm"

    def test_end_to_end_and_independent_runs(self):
        result = showcase(self.root / "local run")
        self.assertEqual(result, showcase())
        self.assertTrue(result["reproduced"])
        self.assertEqual(result["lineage"]["pointer"], "/samples/0")
        self.assertEqual(result["phase_checks"]["midtraining"]["target_shape"], [1, 3])
        self.assertEqual(result["phase_checks"]["posttraining"]["supervised_bytes"], 20)
        evaluation = result["synthetic_cpu_regression"]
        self.assertEqual([evaluation[key + "_rows"] for key in ("train", "validation", "test")],
                         [145, 35, 33])
        self.assertLess(evaluation["test_mse"], evaluation["train_mean_baseline_test_mse"])
        index = decode((self.root / "local run" / "bundle" / "index.json").read_bytes())
        groups = {}
        for source in index["sources"].values():
            self.assertEqual(source["origin"], "synthetic")
            self.assertEqual(groups.setdefault(source["group"], source["split"]), source["split"])
        with self.assertRaises(FileExistsError):
            showcase(self.root / "local run")

    def test_mask_excludes_tool_output(self):
        data, targets = _mask([{"role": "user", "content": "¿Cuánto?"},
                               {"role": "assistant", "tool": "read", "content": "{}"},
                               {"role": "tool", "name": "read", "content": "15"},
                               {"role": "assistant", "content": "15º"}])
        self.assertEqual(len(data), len(targets))
        self.assertEqual(targets[:-4], [-100]*(len(data)-4))
        self.assertEqual(bytes(targets[-4:]).decode(), "15º")

    def test_import_pinned_to_split_source_and_ordinal(self):
        result = build(sources(self.root / "files"), self.bundle)
        report = export_svm(self.bundle, self.path, expected_index=result["index_sha256"])
        data = self.path.read_bytes()
        rows = list(read_svm(self.bundle, self.path, expected_sha256=report["sha256"]))
        self.assertEqual(len(rows), result["rows"][report["table"]])
        self.assertEqual(rows[0][0], [-0.85, -0.8])
        with self.assertRaises(ValueError):
            list(read_svm(self.bundle, self.path, expected_sha256=report["sha256"], split="test"))
        corrupted = b"0.0 1:0 2:0\n" + data.split(b"\n", 1)[1]
        self.path.write_bytes(corrupted)
        with self.assertRaisesRegex(ValueError, "pin mismatch"):
            list(read_svm(self.bundle, self.path, expected_sha256=report["sha256"]))
        with self.assertRaisesRegex(ValueError, "differs"):
            list(read_svm(self.bundle, self.path, expected_sha256=digest(corrupted)))
        with self.assertRaisesRegex(ValueError, "exists"):
            export_svm(self.bundle, self.path)
        self.assertEqual(self.path.read_bytes(), corrupted)

    def test_no_lossy_target_reduction(self):
        manifest = sources(self.root / "files")
        cfg = decode(manifest.read_bytes())
        episode = next(s for s in cfg["sources"] if s["kind"] == "episode")
        path = manifest.parent / episode["path"]
        data = decode(path.read_bytes())
        data["steps"][0]["action"].append(1)
        path.write_bytes(encode(data))
        episode["sha256"] = digest(path.read_bytes())
        manifest.write_bytes(encode(cfg))
        build(manifest, self.bundle)
        with self.assertRaisesRegex(ValueError, "one numeric action"):
            export_svm(self.bundle, self.path)
        self.assertFalse(self.path.exists())
