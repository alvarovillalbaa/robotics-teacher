"""Declarative projection of reviewed structured data."""
from pathlib import Path
import tempfile
import unittest

from examples.project_records import example
from robotics_teacher import build, export_chat, inspect, samples
from robotics_teacher.common import decode, digest, encode
from robotics_teacher.demo import demo


class RecordTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bundle = self.root / "projected"

    def prepare(self, fmt, raw, mapping, **extra):
        (self.root / "input").write_bytes(raw)
        source = {
            "id": "test", "group": "test", "methods": list(mapping), "origin": "synthetic",
            "source_uri": "synthetic:test", "path": "input", "kind": "records", "split": "train",
            "consent": True, "sha256": digest(raw), "license": "authored",
            "projection": {"schema": "robotics-teacher/projection-v1", "format": fmt,
                           "fields": mapping, **extra},
        }
        manifest = self.root / "release.json"
        manifest.write_bytes(encode({"schema": "robotics-teacher/release-v1",
                                     "approved_licenses": ["authored"], "sources": [source]}))
        return manifest

    def test_selected_columns_and_inverse(self):
        result = example(self.root)
        self.assertEqual(result["second_example"]["original"]["record"], 1)
        raw = (self.root / "chat.jsonl").read_bytes()
        self.assertEqual(digest(raw), result["projection"]["sha256"])
        self.assertEqual(decode(raw.splitlines()[1])["messages"][1]["content"], "A4.")
        for path in (self.root / "bundle").rglob("*"):
            if path.is_file():
                self.assertNotIn(b"omit-me", path.read_bytes())

    def test_combined_views_and_preferences(self):
        obj = {"query": "What size paper?", "yes": "A4", "no": "A0",
               "manual": "Use A4 paper in this tray.", "internal": "omit-me"}
        fields = {"dpo": {"prompt": "query", "chosen": "yes", "rejected": "no"},
                  "causal": {"text": "manual"}, "continuation": {"text": "manual"}}
        build(self.prepare("jsonl", encode(obj), fields), self.bundle)
        preference = next(samples(self.bundle, "dpo"))
        self.assertEqual(preference["chosen"], "A4")
        self.assertEqual(next(samples(self.bundle, "causal"))["text"], obj["manual"])
        split = next(samples(self.bundle, "continuation"))
        self.assertEqual(split["prompt"]+split["completion"], obj["manual"])

    def test_empty_requested_target_rejects_all(self):
        manifest = self.prepare("tsv", b"a\tb\nhello\tworld\nx\t\n",
                                {"sft": {"question": "a", "answer": "b"}})
        self.assertFalse(inspect(manifest)["ok"])
        with self.assertRaises(ValueError):
            build(manifest, self.bundle)
        self.assertFalse(self.bundle.exists())

    def test_rejects_unknown_selector_or_code(self):
        for mapping, options in [
            ({"causal": {"text": "import os"}}, {}),
            ({"causal": {"text": "q"}}, {"command": "execute"}),
            ({"sft": {"question": "q", "answer": "q"}}, {}),
        ]:
            path = self.prepare("jsonl", encode({"q": "A?"}), mapping, **options)
            with self.assertRaises(ValueError):
                build(path, self.bundle)

    def test_tool_calls_not_silently_stripped(self):
        demo(self.root / "fixtures")
        build(self.root / "fixtures/release.json", self.bundle)
        output = self.root / "chat.jsonl"
        with self.assertRaisesRegex(ValueError, "tool-aware"):
            export_chat(self.bundle, output)
        self.assertFalse(output.exists())

    def test_chat_rows_retain_roles(self):
        roles = [{"role": "user", "content": "Ready?"}, {"role": "assistant", "content": "Yes."}]
        path = self.prepare("jsonl", encode({"turns": roles}), {"sft": {"messages": "turns"}})
        build(path, self.bundle)
        output = self.root / "train.jsonl"
        export_chat(self.bundle, output)
        self.assertEqual(decode(output.read_bytes()), {"messages": roles})
        with self.assertRaisesRegex(ValueError, "exists"):
            export_chat(self.bundle, output)
