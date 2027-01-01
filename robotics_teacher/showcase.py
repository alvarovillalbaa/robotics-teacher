"""Deterministic CPU exercise from a document, sensor trace, tool call and simulated episodes."""
from pathlib import Path
import tempfile

from .common import digest, encode, require
from .compiler import build, samples, verify
from .demo import synthetic_pdf
from .review import inspect
from .training import export_svm, mse, read_svm, train_regression


def _episode(trial):
    # Synthetic feedback on two unitless signals. No real actions or rewards.
    steps = []
    x, v = (trial - 8.5) / 10, ((trial * 7) % 17 - 8) / 10
    for i in range(10 + trial % 5):
        perturbation = ((trial * 13 + i * 7) % 11 - 5) / 250
        action = round(-0.55 * x - 0.4 * v + perturbation, 8)
        next_x, next_v = round(x + 0.15 * v, 8), round(v + 0.15 * action, 8)
        steps.append({"observation": [x, v], "action": [action], "t": i * 0.15,
                      "next_observation": [next_x, next_v], "done": i == 9 + trial % 5})
        x, v = next_x, next_v
    return {"steps": steps}


def sources(path, pdf=False):
    """Create fresh synthetic fixture files, without importing wearable data."""
    root = Path(path)
    root.mkdir(exist_ok=False, parents=True)
    entries = []

    def add(name, kind, value, methods, *, split="train", **extra):
        raw = value if isinstance(value, bytes) else encode(value)
        (root / name).write_bytes(raw)
        key = name.split(".")[0]
        entries.append(dict(id=key, path=name, sha256=digest(raw), kind=kind, split=split,
                            group=key, source_uri="synthetic:" + key, methods=methods.split(),
                            license="authored", consent=True, origin="synthetic", **extra))

    add("guide.toml", "toml", b'[paper_hinge]\nsides = ["left", "right"]\ncount = 2',
        "causal continuation")
    if pdf:
        add("paper.pdf", "pdf", synthetic_pdf(), "causal continuation")
    add("axis.json", "timeline", {
        "schema": "robotics-teacher/timeline-v1", "sample_unit": "ms",
        "channels": [{"name": "angle", "unit": "deg"}, {"name": "travel", "unit": "mm"}],
        "samples": [[0, 0, 0], [100, 1, 2], [200, 3, 5], [300, 6, 8], [400, 7, 9], [500, 8, 10]],
        "event_unit": "s", "event_offset_s": 0.1,
        "events": [{"id": "test-a", "t": 0, "text": "Hinge moved at the left mark."},
                   {"id": "test-b", "t": 0.2, "text": "Second observation recorded."}],
    }, "causal forecast", context=2, horizon=1)
    add("dialog.json", "chat", {"messages": [
        {"role": "user", "content": "What is the measured travel at 200 ms?"},
        {"role": "assistant", "tool": "read", "content": '{"t_ms":200}'},
        {"role": "tool", "name": "read", "content": "5 mm"},
        {"role": "assistant", "content": "The reading is 5 mm."}
    ]}, "sft")
    # The answer uses the axis observation, so both belong to the same split group.
    entries[-1]["group"] = "axis"
    for trial in range(18):
        split = "train" if trial % 6 < 4 else ("validation" if trial % 6 == 4 else "test")
        add(f"run-{trial:02}.json", "episode", _episode(trial), "behavior_cloning",
            split=split, episode_id=f"run-{trial:02}")
    path = root / "release.json"
    path.write_bytes(encode({"schema": "robotics-teacher/release-v1",
                             "approved_licenses": ["authored"], "sources": entries}))
    return path


def _mask(messages):
    """For this fixture, supervise the final response only, using UTF-8 bytes."""
    require(messages[-1]["role"] == "assistant", "missing final assistant")
    data, labels = [], []
    for i, message in enumerate(messages):
        payload = list(message["content"].encode())
        data.extend(payload)
        labels.extend(payload if i == len(messages)-1 else [-100] * len(payload))
    require(len(data) == len(labels) and any(x == -100 for x in labels), "invalid mask")
    return data, labels


def _run(root, pdf):
    manifest = sources(root / "sources", pdf)
    bundle = root / "bundle"
    preview = inspect(manifest, table="train/midtraining/forecast.jsonl")
    require(preview["ok"], f"review blocked: {preview['rejected']}")
    built = build(manifest, bundle)
    pin = built["index_sha256"]
    verify(bundle, preview["index_sha256"])
    with tempfile.TemporaryDirectory() as repeat:
        path = Path(repeat)
        second = build(sources(path / "sources", pdf), path / "bundle")
        require(second == built, "non-reproducible index")

    docs = [row["text"] for row in samples(bundle, "causal", expected_sha256=pin)]
    windows = list(samples(bundle, "forecast", expected_sha256=pin))
    require(len(windows) == 2 and windows[0]["target"] == [[0.2, 3, 5]]
            and windows[0]["units"] == ["s", "deg", "mm"], "unexpected sensor target")
    messages = next(samples(bundle, "sft", expected_sha256=pin))["messages"]
    data, labels = _mask(messages)
    require(bytes(v for v in labels if v != -100) == b"The reading is 5 mm.", "incorrect mask")
    projections = {}

    def read(split):
        target = root / f"{split}.svm"
        report = export_svm(bundle, target, split=split, expected_index=pin)
        projections[split] = report
        return list(read_svm(bundle, target, expected_sha256=report["sha256"],
                             split=split, expected_index=pin))

    train, validation = read("train"), read("validation")
    score, weights, epoch = train_regression(train, validation)
    baseline = [sum(y for _, y in train)/len(train), 0.0, 0.0]
    test = read("test")
    result = {
        "index_sha256": pin, "reproduced": True, "sources": built["sources"],
        "phase_checks": {"pretraining": {"documents": len(docs), "utf8_bytes": sum(len(x.encode()) for x in docs)},
                         "midtraining": {"forecast_windows": len(windows),
                                         "context_shape": [len(windows[0]["context"]), len(windows[0]["columns"])],
                                         "target_shape": [len(windows[0]["target"]), len(windows[0]["columns"])]},
                         "posttraining": {"message_bytes": len(data), "supervised_bytes": len(data) - labels.count(-100)}},
        "lineage": preview["sample"]["original"], "projections": projections,
        "synthetic_cpu_regression": {
            "train_rows": len(train), "validation_rows": len(validation), "test_rows": len(test),
            "selected_epoch": epoch, "validation_mse": score, "test_mse": mse(test, weights),
            "train_mean_baseline_test_mse": mse(test, baseline),
        },
    }
    (root / "report.json").write_bytes(encode(result))
    return result


def showcase(output=None, *, pdf=False):
    if output is None:
        with tempfile.TemporaryDirectory() as tmp:
            return _run(Path(tmp), pdf)
    root = Path(output)
    root.mkdir(exist_ok=False, parents=True)
    return _run(root, pdf)
