"""Non-device inputs, privacy boundaries, phase placement and release review."""
import base64
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

from robotics_teacher import TextAdapter, adapt, build, inspect, samples, verify
from robotics_teacher.common import decode, digest, encode
from robotics_teacher.demo import demo, _png


def timeline():
    return {"schema": "robotics-teacher/timeline-v1", "sample_unit": "ms",
            "channels": [{"name": "angle", "unit": "deg"}],
            "samples": [[0, 0], [100, 1], [200, 3], [300, 6], [400, 7], [500, 8]],
            "event_unit": "s", "event_offset_s": 0.1, "events": [
                {"id": "a", "t": 0, "text": "Entrada de prueba."},
                {"id": "b", "t": 0.1, "text": "Objetivo futuro."},
                {"id": "c", "t": 0.2, "text": "Siguiente ventana."}]}


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.root = Path(area.name)
        self.src, self.dest = self.root / "source", self.root / "bundle"
        self.src.mkdir()
        self.file = self.src / "release.json"
        self.sources = []

    def add(self, name, kind, value, methods, **options):
        raw = value if isinstance(value, bytes) else encode(value)
        (self.src / name).write_bytes(raw)
        source = dict(id=name, group=name, path=name, kind=kind, source_uri="synthetic:" + name,
                      license="authored", consent=True, sha256=digest(raw),
                      methods=methods.split(), origin="synthetic", split="train")
        self.sources.append(source)
        source.update(options)
        self.write()
        return source

    def write(self):
        self.file.write_bytes(encode({"schema": "robotics-teacher/release-v1",
                                     "approved_licenses": ["authored"], "sources": self.sources}))

    def test_timeline_offsets_context_and_no_future(self):
        self.add("axis", "timeline", timeline(), "causal forecast", context=2, horizon=1)
        preview = inspect(self.file, table="train/midtraining/forecast.jsonl", row=1)
        self.assertTrue(preview["ok"])
        self.assertEqual(preview["sample"]["original"]["pointer"], "/samples/3")
        result = build(self.file, self.dest)
        self.assertEqual(preview["index_sha256"], result["index_sha256"])
        first, second = list(samples(self.dest, "forecast"))
        self.assertEqual(first["context"], [[0, 0], [0.1, 1]])
        self.assertEqual(first["target"], [[0.2, 3]])
        self.assertEqual(first["units"], ["s", "deg"])
        self.assertEqual([e["event_id"] for e in first["events"]], ["a"])
        self.assertEqual([e["event_id"] for e in second["events"]], ["c"])
        self.assertEqual([e["event_id"] for e in samples(self.dest, "causal")], ["a", "b", "c"])

    def test_invalid_clocks_and_missing_samples(self):
        cases = [
            {"event_offset_s": None}, {"sample_unit": "inferred"}, {"event_offset_s": 0.001},
            {"channels": [{"name": "height"}]}, {"samples": [[0, None]]},
            {"samples": [[0, 1], [0, 2]]}, {"events": []},
        ]
        for change in cases:
            with self.subTest(change=change):
                self.sources.clear()
                self.add("axis", "timeline", {**timeline(), **change}, "forecast", context=2, horizon=1)
                with self.assertRaises(ValueError):
                    build(self.file, self.dest)
                self.assertFalse(self.dest.exists())

    def test_toml_and_phase_overrides(self):
        self.add("config", "toml", b'[demo]\nparts = ["pin", "arm"]', "causal continuation",
                 phases={"causal": "midtraining", "continuation": "posttraining"})
        build(self.file, self.dest)
        row = next(samples(self.dest, "causal", phase="midtraining"))
        self.assertEqual(decode(row["text"]), {"demo": {"parts": ["pin", "arm"]}})
        with self.assertRaisesRegex(ValueError, "unknown phase"):
            list(samples(self.dest, "causal", phase="../pretraining"))
        self.assertEqual(inspect(self.dest)["sources"]["config"]["recipes"]["causal"], "v1")

    def test_incompatible_phase(self):
        self.add("notice", "text", b"sample", "causal", phases={"causal": "posttraining"})
        with self.assertRaisesRegex(ValueError, "incompatible phase"):
            build(self.file, self.dest)

    def test_rejections_before_release(self):
        self.add("left", "toml", b"# comment only", "causal")
        self.add("bad", "text", b"private secret", "causal", consent=False)
        self.add("opaque", "binary", b"\x00\xff", "media")
        review = inspect(self.file)
        self.assertFalse(review["ok"])
        self.assertEqual(review["accepted"], 1)
        self.assertEqual(review["decoded"], 0)
        self.assertEqual({e["source_id"] for e in review["rejected"] if "source_id" in e}, {"left", "bad"})
        self.assertNotIn("private secret", str(review))
        self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_trace_validates_source_and_asset(self):
        demo(self.root / "legacy")
        manifest = self.root / "legacy" / "release.json"
        build(manifest, self.dest)
        table = "train/midtraining/alignment.jsonl"
        view = inspect(self.dest, table=table, manifest=manifest)
        self.assertEqual(view["sample"]["original"]["event_id"], "test-event-1")
        self.assertNotIn("private_note", str(view))
        with self.assertRaisesRegex(ValueError, "unknown table"):
            inspect(self.dest, table="../source")
        (manifest.parent / "frame.raw").write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "pin mismatch"):
            inspect(self.dest, table=table, manifest=manifest)

    def test_trace_checks_the_next_observation_frame(self):
        state = {"frame_ref": "side"}
        step = {"observation": [0], "action": [1], "t": 0, "next_observation": state,
                "done": True, "reward": 1}
        frame = self.src / "side.png"
        frame.write_bytes(_png())
        pin = {"kind": "image", "path": frame.name, "sha256": digest(frame.read_bytes())}
        self.add("move", "episode", {"steps": [step]}, "offline_rl", frames={"side": pin})
        build(self.file, self.dest)
        table = "train/posttraining/offline_rl.jsonl"
        sample = inspect(self.dest, table=table, manifest=self.file)["sample"]
        self.assertEqual(sample["original"]["frames"], {"side": frame.name})
        frame.write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "pin mismatch"):
            inspect(self.dest, table=table, manifest=self.file)

    def test_explicit_reviewer_supplied_decoder(self):
        self.add("entry", "local", b"01", "causal", decoder="os.system")
        with self.assertRaisesRegex(ValueError, "unknown kind"):
            build(self.file, self.dest)
        build(self.file, self.dest, text_adapters={"local": TextAdapter("v2", lambda raw: [raw.hex()])})
        self.assertEqual(inspect(self.dest)["sources"]["entry"]["adapter_version"], "v2")

    def test_no_cross_split_episode_projection(self):
        episode = {"steps": [{"observation": [3], "action": [2], "t": 0, "next_observation": [2],
                              "reward": 1, "done": True}]}
        self.add("left", "episode", episode, "offline_rl")
        del episode["steps"][0]["reward"]
        self.add("right", "episode", episode, "behavior_cloning", split="test")
        with self.assertRaisesRegex(ValueError, "demonstration leakage"):
            build(self.file, self.dest)

    def test_parent_episodes(self):
        self.add("a", "text", b"Trial start", "causal", episode_id="ep")
        self.add("b", "text", b"Trial end", "causal", episode_id="ep", split="test")
        with self.assertRaisesRegex(ValueError, "episode leakage"):
            build(self.file, self.dest)

    def test_numeric_spellings_cannot_move_a_demonstration_to_test(self):
        first = {"observation": [3, 0], "action": [2], "t": 0, "next_observation": [2], "done": True}
        second = {**first, "observation": [3.0, -0.0], "action": [2.0], "t": 1}
        self.add("train-run", "episode", {"steps": [first]}, "behavior_cloning")
        self.add("test-run", "episode", {"steps": [second]}, "behavior_cloning", split="test")
        with self.assertRaisesRegex(ValueError, "demonstration leakage"):
            build(self.file, self.dest)
        self.assertFalse(self.dest.exists())

    def test_numeric_spellings_across_forecast_decoders(self):
        self.add("events", "timeline", timeline(), "forecast", context=2, horizon=1)
        self.add("raw", "signals", b"t,angle\n0,0\n0.1,1\n0.2,3\n", "forecast",
                 context=2, horizon=1, split="test")
        with self.assertRaisesRegex(ValueError, "window leakage"):
            build(self.file, self.dest)

    def repin(self, table, rows):
        index = decode((self.dest / "index.json").read_bytes())
        raw = b"".join(map(encode, rows))
        (self.dest / table).write_bytes(raw)
        index["files"][table] = digest(raw)
        (self.dest / "index.json").write_bytes(encode(index))

    def test_verifier_rejects_future_context_events(self):
        self.add("axis", "timeline", timeline(), "forecast", context=2, horizon=1)
        build(self.file, self.dest)
        rows = list(samples(self.dest, "forecast"))
        rows[0]["events"][0]["sample"] = 2  # First target, outside the two inputs.
        self.repin("train/midtraining/forecast.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "forecast event"):
            verify(self.dest)

    def test_verifier_rechecks_episode_boundaries_and_shared_projection(self):
        demo(self.root / "example")
        build(self.root / "example" / "release.json", self.dest)
        rows = list(samples(self.dest, "offline_rl"))
        for n, change in [(0, {"done": True}), (1, {"done": False}), (1, {"step": 3}),
                          (1, {"t": rows[0]["t"]}), (0, {"next_observation": ["gap"]}),
                          (1, {"action": ["different BC label"]})]:
            with self.subTest(change=change):
                invalid = [dict(row) for row in rows]
                invalid[n].update(change)
                self.repin("train/posttraining/offline_rl.jsonl", invalid)
                with self.assertRaisesRegex(ValueError, "episode"):
                    verify(self.dest)

    def test_repinned_corrupt_rows(self):
        self.add("axis", "timeline", timeline(), "forecast", context=2, horizon=1)
        build(self.file, self.dest)
        key = "train/midtraining/forecast.jsonl"
        lines = list(map(decode, (self.dest / key).read_bytes().splitlines()))
        lines[0]["target"][0].append(99)
        self.repin(key, lines)
        with self.assertRaisesRegex(ValueError, "invalid forecast"):
            verify(self.dest)

    def test_too_large_and_external_data(self):
        source = self.add("x", "text", b"secret", "causal")
        source["path"] = str(self.src / "x")
        self.write()
        with self.assertRaisesRegex(ValueError, "escapes"):
            build(self.file, self.dest)
        source["path"] = "x"
        self.write()
        with (self.src / "x").open("wb") as stream:
            stream.truncate(64 * 1024**2 + 1)
        with self.assertRaisesRegex(ValueError, "64 MiB"):
            build(self.file, self.dest)

    def test_workbench_after_and_backup_refusal(self):
        export = self.root / "transfer.json"
        export.write_bytes(encode({"schema": "memory/backup-v1"}))
        for_media = dict(consent=True, license="authored", group="trial", origin="synthetic")
        with self.assertRaisesRegex(ValueError, "memory/v1"):
            adapt(export, self.dest, **for_media)
        photo = "data:image/png;base64," + base64.b64encode(_png()).decode()
        export.write_bytes(encode({"schema": "workbench.v1", "book": {"steps": {}, "parts": [
            {"note": "asymmetric", "at": "2027-01-01T10:00:00Z", "photo": photo, "photoAfter": photo}
        ]}}))
        result = adapt(export, self.dest, **for_media)
        self.assertEqual(result["attachments_excluded"], 2)
        full = adapt(export, self.root / "with", include_media=True, **for_media)
        review = inspect(full["release"])
        self.assertEqual(review["origins"], {"synthetic": 2})
        self.assertEqual(review["rows"].get(next(p for p in review["rows"] if p.endswith("media.jsonl"))), 2)
        self.assertTrue(all(s["parent_sha256"] == digest(export.read_bytes()) for s in review["sources"].values()))

    @unittest.skipUnless(find_spec("pypdf"), "install the pdf extra")
    def test_pdf(self):
        from robotics_teacher.demo import synthetic_pdf
        for bad in (b"not a PDF", synthetic_pdf("")):
            self.sources.clear()
            self.add("paper", "pdf", bad, "causal")
            with self.assertRaisesRegex(ValueError, "malformed"):
                build(self.file, self.dest)
        self.sources.clear()
        self.add("paper", "pdf", synthetic_pdf("Synthetic record"), "causal")
        build(self.file, self.dest)
        self.assertEqual(next(samples(self.dest, "causal"))["text"].strip(), "Synthetic record")

    def test_corrected_note_preserves_history_without_spurious_alignment(self):
        photo = "data:image/png;base64," + base64.b64encode(_png()).decode()
        export = self.root / "file.json"
        export.write_bytes(encode({"schema": "workbench.v1", "book": {"steps": {}, "parts": [
            {"note": "right", "at": "2027-01-01T10:00:00Z", "photo": photo,
             "corrections": [{"note": "left", "details": "private"}]}
        ]}}))
        result = adapt(export, self.root / "review", consent=True, group="test", include_media=True,
                       license="authored", origin="synthetic")
        build(result["release"], self.dest)
        review = inspect(self.dest)
        self.assertTrue(all(s["source_uri"].endswith("#/book/parts/0") for s in review["sources"].values()))
        self.assertFalse(any("alignment" in table for table in review["rows"]))
        row = next(samples(self.dest, "causal", split=next(iter(review["splits"]))))
        self.assertEqual(decode(row["text"]), {"original": "right", "corrections": ["left"]})

    def test_separate_provenance(self):
        self.add("fixture", "text", b"Synthetic fixture", "causal")
        self.add("guess", "text", b"Model proposal", "causal", origin="inferred")
        build(self.file, self.dest)
        self.assertEqual([r["source_id"] for r in samples(self.dest, "causal", origin="synthetic")],
                         ["fixture"])
        from robotics_teacher import export_model_data
        with self.assertRaisesRegex(ValueError, "one origin"):
            export_model_data(self.dest, self.root / "training")

    def test_verify_streams_tables_and_assets(self):
        from unittest.mock import patch
        self.add("audio", "binary", b"raw", "media")
        self.add("records", "text", b"Reference", "causal")
        build(self.file, self.dest)
        original = Path.read_bytes

        def guarded(path):
            if path.name != "index.json":
                raise AssertionError("whole-file table or media read")
            return original(path)

        with patch.object(Path, "read_bytes", guarded):
            result = verify(self.dest)
            self.assertEqual(result["sources"], 2)

    def test_model_data_requires_supplied_pin(self):
        from robotics_teacher import export_model_data
        self.add("one", "text", b"Reference one", "causal")
        self.add("two", "text", b"Reference two", "causal")
        report = build(self.file, self.dest)
        output = self.root / "train.jsonl"
        with self.assertRaisesRegex(ValueError, "index pin"):
            export_model_data(self.dest, output, expected_sha256="0"*64)
        self.assertFalse(output.exists())
        self.assertEqual(export_model_data(self.dest, output,
                                          expected_sha256=report["index_sha256"])["records"], 2)
