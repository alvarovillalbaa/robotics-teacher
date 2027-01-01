import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from robotics_teacher import build, export_model_data, verify
from robotics_teacher.common import digest, encode
from robotics_teacher.demo import demo
from robotics_teacher.compiler import PHASE


class TeacherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "source"
        self.dest = self.root / "bundle"
        demo(self.src)
        self.file = self.src / "release.json"
        self.config = json.loads(self.file.read_bytes())
        self.entry = {row["id"]: row for row in self.config["sources"]}

    def compile(self, **kw):
        self.file.write_bytes(encode(self.config))
        return build(self.file, self.dest, **kw)

    def replace(self, key, data, **values):
        entry = self.entry[key]
        payload = data if type(data) is bytes else encode(data)
        (self.src / entry["path"]).write_bytes(payload)
        entry.update(values, sha256=digest(payload))

    def invalid(self, pattern):
        with self.assertRaisesRegex(ValueError, pattern):
            self.compile()
        self.assertFalse(self.dest.exists())
        self.assertEqual(list(self.root.glob(".teacher-*")), [])

    def rows(self, method, split="train"):
        table = self.dest / split / PHASE[method] / f"{method}.jsonl"
        return list(map(json.loads, table.read_bytes().splitlines()))

    def test_end_to_end_and_stable_replay(self):
        result = self.compile()
        self.assertEqual(result, verify(self.dest, result["index_sha256"]))
        self.assertEqual(set(PHASE), {Path(k).stem for k in result["rows"]})
        self.assertEqual(result, build(self.file, self.root / "repeat"))
        self.assertEqual(self.rows("forecast")[0]["target"], [[0.3, 4, 8]])
        self.assertEqual(self.rows("temporal_alignment", "test")[0]["asset"]["samples"], 8000)
        self.assertEqual([x["reward"] for x in self.rows("offline_rl")], [0, 1])
        self.assertNotIn("reward", self.rows("behavior_cloning")[0])
        self.assertEqual(json.loads(self.rows("causal", "validation")[0]["text"])["part"], "magnet")
        self.assertIn("tool", self.rows("sft")[0]["messages"][1])

    def test_wearable_policy(self):
        self.compile()
        rows = self.rows("alignment")
        row = next(r for r in rows if r["source_id"] == "note")
        self.assertEqual(row["target_type"], "event_note")
        self.assertEqual((self.dest / row["asset"]["path"]).read_bytes(), b"\x00\xff")
        for path in self.dest.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"private_note", path.read_bytes())

    def test_text_only_does_not_export_wearable_bytes(self):
        self.entry["note"]["methods"] = ["causal"]
        self.compile()
        self.assertFalse((self.dest / "assets" / digest(b"\x00\xff")).exists())

    def test_wearable_requires_separate_asset_pin(self):
        self.entry["note"].pop("attachment")
        self.invalid("explicit pin")

    def test_bad_wearable_path(self):
        self.entry["note"]["attachment"]["path"] = "../frame.raw"
        self.invalid("escapes")

    def test_unknown_license_or_unapproved(self):
        self.entry["trace"]["license"] = "revoked"
        self.invalid("not approved")

    def test_no_consent_even_if_truthy(self):
        self.entry["note"]["consent"] = 1
        self.invalid("not approved")

    def test_no_silent_fallback(self):
        self.entry["motion"]["methods"].append("dpo")
        self.invalid("incompatible")

    def test_stale_evidence(self):
        (self.src / "trace.json").write_bytes(b"{}")
        self.invalid("pin mismatch")

    def test_symlink(self):
        real = self.src / "bench.md"
        link = self.src / "alias.txt"
        link.symlink_to(real)
        self.entry["bench"]["path"] = link.name
        self.invalid("symlink")

    def test_duplicate_source_ids(self):
        self.entry["bench"]["id"] = "trace"
        self.invalid("duplicate")

    def test_normalized_leak_across_different_methods(self):
        self.replace("parts", b" the synthetic BENCH has three slots.  Slot A contains a magnet.\n",
                     kind="text", methods=["continuation"])
        self.invalid("leakage")

    def test_origin_and_group_leak(self):
        self.entry["parts"]["group"] = "bench"
        self.invalid("group leakage")
        self.entry["parts"]["group"] = "parts"
        self.entry["parts"]["source_uri"] = "synthetic:counter"
        self.invalid("origin leakage")

    def test_bad_preference(self):
        self.replace("choice", {"prompt": "what", "chosen": "x", "rejected": "x "})
        self.invalid("identical preference")

    def test_mismatched_tool(self):
        trace = json.loads((self.src / "trace.json").read_bytes())
        trace["messages"][2]["name"] = "set"
        self.replace("trace", trace)
        self.invalid("matching action")

    def test_no_imaginary_rewards(self):
        obj = json.loads((self.src / "motion.json").read_bytes())
        del obj["steps"][0]["reward"]
        self.replace("motion", obj)
        self.invalid("partial rewards")
        del obj["steps"][1]["reward"]
        self.replace("motion", obj)
        self.invalid("incompatible")
        self.entry["motion"]["methods"] = ["behavior_cloning"]
        self.compile()
        self.assertFalse((self.dest / "train/posttraining/offline_rl.jsonl").exists())

    def test_sequence_order(self):
        obj = json.loads((self.src / "motion.json").read_bytes())
        obj["steps"][1]["t"] = 0
        self.replace("motion", obj)
        self.invalid("increase")

    def test_episode_frame_pins_and_deduplication(self):
        obj = json.loads((self.src / "motion.json").read_bytes())
        obj["steps"][0]["next_observation"] = obj["steps"][1]["observation"] = {
            "frame_ref": "side", "position": 1}
        self.replace("motion", obj)
        self.invalid("undeclared episode frame")
        ref = self.entry["red"]
        self.entry["motion"]["frames"] = {"side": {k: ref[k] for k in ("kind","path","sha256")}}
        self.compile()
        step = self.rows("offline_rl")[0]["next_observation"]
        self.assertEqual(step, self.rows("behavior_cloning")[1]["observation"])
        self.assertEqual(step["frame_ref"]["path"], "assets/" + ref["sha256"])
        self.assertEqual(len(list((self.dest / "assets").iterdir())), 3)

    def test_sensitive_extra_chat_fields_are_rejected(self):
        obj = json.loads((self.src / "trace.json").read_bytes())
        obj["messages"][0]["private"] = True
        self.replace("trace", obj)
        self.invalid("invalid chat fields")

    def test_intervals_validated(self):
        self.entry["silence"]["annotations"]["intervals"][0]["stop_s"] = 1.1
        self.invalid("past WAV")

    def test_nonfinite_data(self):
        self.replace("reading", b"t,x\n0,NaN\n")
        self.invalid("non-finite")

    def test_duplicate_json_keys(self):
        self.replace("choice", b'{"x":true,"x":false}')
        self.invalid("duplicate JSON")

    def test_custom_source_adapter_and_utf8_chunks(self):
        self.replace("bench", b"abc", kind="custom", methods=["causal"])
        original = "ñ🌍" * 1234
        self.compile(text_adapters={"custom": lambda data: [original]})
        chunks = [r["text"] for r in self.rows("causal") if r["source_id"] == "bench"]
        self.assertEqual("".join(chunks), original)
        self.assertTrue(all(len(item.encode()) <= 4096 for item in chunks))

    def test_docx(self):
        doc = io.BytesIO()
        with zipfile.ZipFile(doc, "w") as archive:
            archive.writestr("word/document.xml",
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:p><w:r><w:t>Ejemplo de archivo local</w:t></w:r></w:p></w:document>')
        self.replace("bench", doc.getvalue(), kind="docx")
        self.compile()
        self.assertEqual(self.rows("causal")[0]["text"], "Ejemplo de archivo local")

    def test_video_sidecar(self):
        # Opaque test bytes route media and labels without claiming video decoding.
        self.replace("red", b"\0\0\0\x18ftypisom", kind="video",
                     annotations={"intervals": [{"start_s": 0, "stop_s": 1, "text": "test interval"}]},
                     methods=["temporal_alignment"])
        self.compile()
        self.assertEqual(self.rows("temporal_alignment")[0]["asset"]["container"], "iso-bmff")

    def test_row_mutation(self):
        result = self.compile()
        with self.assertRaisesRegex(ValueError, "index pin"):
            verify(self.dest, "0" * 64)
        (self.dest / "train/posttraining/sft.jsonl").write_text("{}")
        with self.assertRaisesRegex(ValueError, "content mismatch"):
            verify(self.dest, result["index_sha256"])

    def test_no_overwrites(self):
        self.compile()
        with self.assertRaisesRegex(ValueError, "exists"):
            self.compile()

    def test_consumption(self):
        from examples.fit_scalar import fit
        from robotics_teacher import samples
        result = self.compile()
        self.assertEqual(fit(self.dest), {"train_rows": 2, "slope": 1, "bias": 1, "train_mse": 0})
        test = list(samples(self.dest, "media", split="test", expected_sha256=result["index_sha256"]))
        self.assertEqual(test[0]["source_id"], "silence")
        with self.assertRaisesRegex(ValueError, "unknown view"):
            list(samples(self.dest, "media", split="../train"))

    def test_export_model_data(self):
        self.compile()
        dest = self.root / "model-data.jsonl"
        result = export_model_data(self.dest, dest)
        data = dest.read_bytes()
        self.assertEqual(digest(data), result["sha256"])
        self.assertEqual(len(data.splitlines()), 2)
        self.assertNotIn(b"synthetic:parts", data)
        self.assertEqual(set(json.loads(data.splitlines()[0])),
                         {"record_id", "group_id", "text", "source_uri", "source_revision", "license"})


if __name__ == "__main__":
    unittest.main()
