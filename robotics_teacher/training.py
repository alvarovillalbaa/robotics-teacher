"""A narrow, auditable trainer bridge for numeric behavior cloning."""
import math
from pathlib import Path
import shutil
import tempfile

from .common import decode, file_digest, finite, local, require
from .compiler import samples


def _numeric(rows):
    """Keep row order so a training row maps back to one episode step."""
    width, previous, step, seen = None, None, 0, set()
    for row in rows:
        features, target = row["observation"], row["action"]
        require(type(features) is list and 1 <= len(features) <= 1024
                and all(finite(x) for x in features), "expected a flat numeric observation")
        require(type(target) is list and len(target) == 1 and finite(target[0]),
                "expected one numeric action as a vector")
        if width is None:
            width = len(features)
        require(len(features) == width, "inconsistent feature width")
        source = row["source_id"]
        if previous != source:
            require(source not in seen, "interleaved episodes")
            seen.add(source)
            previous, step = source, 0
        require(step == row["step"], "episode step out of sequence")
        require(all(abs(v) <= 2**53 for v in [*features, *target] if type(v) is int),
                "integer precision loss")
        yield [float(v) for v in features], float(target[0])
        step += 1


def _parse(line):
    tokens = line.decode("ascii").split()
    require(len(tokens) > 1, "empty feature vector")
    features = []
    for i, token in enumerate(tokens[1:], 1):
        key, value = token.split(":")
        require(key == str(i), "expected ordered, one-based features")
        features.append(float(value))
    label = float(tokens[0])
    require(math.isfinite(label) and all(map(math.isfinite, features)), "non-finite sample")
    return features, label


def read_svm(bundle, path, *, expected_sha256, split="train", expected_index=None):
    """Verify every exported row against the original ordered BC examples."""
    source = Path(path)
    require(source.is_file() and not source.is_symlink() and source.stat().st_size <= 128 * 1024**2,
            "expected a local LIBSVM file up to 128 MiB")
    require(file_digest(source) == expected_sha256, "LIBSVM pin mismatch")
    rows = samples(bundle, "behavior_cloning", split=split, expected_sha256=expected_index)
    with source.open("rb") as stream:
        for expected, line in zip(_numeric(rows), stream, strict=True):
            parsed = _parse(line)
            require(parsed == expected, "LIBSVM row differs from projected observation/action")
            yield parsed


def export_svm(bundle, destination, *, split="train", expected_index=None):
    """Standard LIBSVM regression file with a separately pinned source table."""
    target = Path(destination)
    require(not target.exists() and not target.is_symlink(), "destination exists")
    target.parent.mkdir(parents=True, exist_ok=True)
    table = f"{split}/posttraining/behavior_cloning.jsonl"
    rows = samples(bundle, "behavior_cloning", split=split, expected_sha256=expected_index)
    index = local(Path(bundle), "index.json").read_bytes()
    ledger = decode(index)["sources"]
    origins = {s.get("origin", "unspecified") for s in ledger.values()
               if s["split"] == split and "behavior_cloning" in s["methods"]}
    require(len(origins) == 1, "project one origin per LIBSVM export")
    length = width = count = 0
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "projection.svm"
        with stage.open("wb") as stream:
            for features, label in _numeric(rows):
                width = len(features)
                row = [repr(label)] + [f"{i}:{v!r}" for i, v in enumerate(features, 1)]
                length += stream.write((" ".join(row) + "\n").encode("ascii"))
                count += 1
                require(length <= 128 * 1024**2, "LIBSVM file too large")
        pin = file_digest(stage)
        require(count and sum(1 for _ in read_svm(bundle, stage, expected_sha256=pin, split=split,
                                                expected_index=expected_index)) == count, "size mismatch")
        with stage.open("rb") as source, target.open("xb") as out:
            shutil.copyfileobj(source, out)
    return {"schema": "robotics-teacher/libsvm-v1", "origin": origins.pop(), "sha256": pin, "records": count,
            "features": width, "targets": 1, "table": table,
            "index_sha256": file_digest(local(Path(bundle), "index.json")), "table_sha256": decode(index)["files"][table]}


def train_regression(train, validation):
    """Batch gradient descent. Select the epoch using only the validation set."""
    require(train and validation, "empty split")
    width = len(train[0][0])
    require(all(len(row) == width for rows in (train, validation) for row, _ in rows),
            "different widths across splits")
    weights = [0.0] * (1 + width)
    best = None
    for epoch in range(1, 81):
        grad = [0.0] * len(weights)
        for features, y in train:
            x = [1.0, *features]
            error = sum(a * b for a, b in zip(weights, x, strict=True)) - y
            for i, value in enumerate(x):
                grad[i] += error * value
        weights = [w - 0.3 * g / len(train) for w, g in zip(weights, grad, strict=True)]
        score = mse(validation, weights)
        if best is None or score < best[0]:
            best = (score, weights, epoch)
    return best


def mse(rows, weights):
    require(rows, "empty evaluation")
    loss = sum((sum(a*b for a, b in zip(weights, [1.0, *x], strict=True)) - y)**2
               for x, y in rows) / len(rows)
    require(math.isfinite(loss), "training diverged")
    return loss


def export_chat(bundle, destination, *, split="train", phase="posttraining", expected_index=None):
    """Emit the role/content subset accepted by common chat-template trainers."""
    from .common import encode
    from .compiler import verify
    root = Path(bundle)
    pin = verify(root, expected_index)["index_sha256"]
    index = decode(local(root, "index.json").read_bytes())
    rows = samples(root, "sft", split=split, phase=phase, expected_sha256=pin)
    target = Path(destination)
    require(not target.exists() and not target.is_symlink(), "destination exists")
    target.parent.mkdir(parents=True, exist_ok=True)
    count, origins = 0, set()
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "chat.jsonl"
        with stage.open("wb") as stream:
            for row in rows:
                origins.add(index["sources"][row["source_id"]].get("origin", "unspecified"))
                require(len(origins) == 1, "project one origin per chat export")
                messages = row["messages"]
                require(all(message.keys() == {"role", "content"} for message in messages),
                        "use a tool-aware trainer for conversations with calls")
                stream.write(encode({"messages": messages}))
                count += 1
        require(count, "empty chat export")
        replay = samples(root, "sft", split=split, phase=phase, expected_sha256=pin)
        with stage.open("rb") as stream:
            for line, row in zip(stream, replay, strict=True):
                require(decode(line) == {"messages": row["messages"]}, "chat projection changed")
        content_pin = file_digest(stage)
        with stage.open("rb") as stream, target.open("xb") as out:
            shutil.copyfileobj(stream, out)
    return {"schema": "robotics-teacher/chat-jsonl-v1", "origin": origins.pop(),
            "records": count, "sha256": content_pin, "index_sha256": pin,
            "table": f"{split}/{phase}/sft.jsonl"}
