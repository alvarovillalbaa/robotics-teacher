"""Offline load forecasting on independent synthetic facilities.

The model sees 24 hourly observations per window. Fit a separate regularized
linear predictor at each lead, then evaluate on held-out facilities.
"""
from collections import defaultdict
from math import cos, pi, sqrt
from pathlib import Path
from random import Random
from statistics import fmean
from tempfile import TemporaryDirectory

from .common import digest, encode, require
from .compiler import build, samples

CONTEXT, HORIZON, WINDOWS_PER_SITE = 24, 4, 12
GROUPS = {"train": 30, "validation": 6, "test": 8}
TEST_SEED = 271828


def _facility(seed: int) -> bytes:
    rng = Random(seed)
    base, amplitude = rng.uniform(2, 8), rng.uniform(1, 4)
    phase = rng.randrange(9, 18)
    weather = rng.uniform(-0.4, 0.4)
    lines = ["t,load_kw"]
    for hour in range(WINDOWS_PER_SITE * (CONTEXT + HORIZON)):
        weather = 0.93 * weather + rng.uniform(-0.22, 0.22)
        cycle = cos(2 * pi * (hour - phase) / 24)
        irregular = rng.uniform(-0.15, 0.15)
        demand = base + amplitude * (1 + cycle) + weather + irregular
        lines.append(f"{hour},{max(demand, 0.0):.6f}")
    return ("\n".join(lines) + "\n").encode()


def _corpus(directory, test_seed):
    directory.mkdir()
    entries = []
    for split, count in GROUPS.items():
        for i in range(count):
            family = {"train": 11, "validation": 12, "test": test_seed}[split]
            # Split namespaces remain disjoint even if the user picks seed 11 or 12.
            key = f"{split}-{family}-{i:02}"
            raw = _facility(int(digest(key.encode())[:16], 16))
            path = directory / (key + ".csv")
            path.write_bytes(raw)
            entries.append(dict(id=key, group=key, split=split, kind="signals",
                                source_uri="synthetic:load-v1/" + key, path=path.name,
                                sha256=digest(raw), consent=True, license="authored",
                                origin="synthetic", methods=["forecast"],
                                context=CONTEXT, horizon=HORIZON))
    manifest = directory / "release.json"
    manifest.write_bytes(encode({"schema": "robotics-teacher/release-v1",
                                 "approved_licenses": ["authored"], "sources": entries}))
    return manifest


def _windows(bundle, pin, split):
    rows = samples(bundle, "forecast", split=split, origin="synthetic", expected_sha256=pin)
    result = []
    for row in rows:
        require(row["columns"] == ["t", "load_kw"] and len(row["context"]) == CONTEXT
                and len(row["target"]) == HORIZON, "unexpected forecast shape")
        history = [pair[1] for pair in row["context"]]
        target = [pair[1] for pair in row["target"]]
        result.append((row["source_id"], history, target))
    require(len(result) == GROUPS[split] * WINDOWS_PER_SITE, "missing windows")
    return result


def _features(history):
    require(len(history) == CONTEXT, "expected just the preceding 24 readings")
    return [1.0, history[-1], history[-2], history[-4], history[-7], history[-13],
            *history[:HORIZON], fmean(history)]


def _dot(left, right):
    return sum(a*b for a, b in zip(left, right, strict=True))


def _ridge(rows, penalty):
    """Solve XᵀX + λI with pivoting for four targets. Leave the intercept free."""
    x = [_features(history) for _, history, _ in rows]
    y = [target for _, _, target in rows]
    cols = list(zip(*x, strict=True))
    target_cols = list(zip(*y, strict=True))
    system = [[_dot(left, right) for right in cols + target_cols] for left in cols]
    n = len(cols)
    for i in range(1, n):
        system[i][i] += penalty
    for i in range(n):
        k = max(range(i, n), key=lambda k: abs(system[k][i]))
        system[i], system[k] = system[k], system[i]
        pivot = system[i][i]
        require(abs(pivot) > 1e-10, "singular ridge system")
        system[i] = [v / pivot for v in system[i]]
        for k in range(n):
            if k != i:
                factor = system[k][i]
                system[k] = [a - factor*b for a, b in zip(system[k], system[i], strict=True)]
    return list(zip(*(row[n:] for row in system), strict=True))


def _metrics(rows, predict):
    errors = defaultdict(list)
    for site, history, target in rows:
        for guess, value in zip(predict(history), target, strict=True):
            errors[site].append(guess - value)
    all_errors = [v for site in errors.values() for v in site]
    return {"mae_kw": fmean(map(abs, all_errors)),
            "rmse_kw": sqrt(fmean(e*e for e in all_errors)),
            "site_mae_kw": {k: fmean(map(abs, v)) for k, v in errors.items()}}


def _run(root, test_seed):
    manifest = _corpus(root / "sources", test_seed)
    bundle = root / "bundle"
    pin = build(manifest, bundle)["index_sha256"]
    train = _windows(bundle, pin, "train")
    validation = _windows(bundle, pin, "validation")
    mean = fmean(y for _, _, target in train for y in target)

    def fitted(weights):
        return lambda history: [_dot(_features(history), w) for w in weights]

    candidates = []
    for penalty in (0.01, 1.0, 100.0):
        weights = _ridge(train, penalty)
        score = _metrics(validation, fitted(weights))["mae_kw"]
        candidates.append((score, penalty, weights))
    validation_mae, selected, weights = min(candidates)
    # No test values, identifiers or target statistics enter model selection.
    test = _windows(bundle, pin, "test")
    predictors = {"train_mean": lambda _: [mean] * HORIZON,
                  "persistence": lambda h: [h[-1]] * HORIZON,
                  "same_hour_yesterday": lambda h: h[:HORIZON],
                  "ridge": fitted(weights)}
    scores = {name: _metrics(test, f) for name, f in predictors.items()}
    daily = scores["same_hour_yesterday"]["site_mae_kw"]
    wins = sum(v < daily[k] for k, v in scores["ridge"]["site_mae_kw"].items())
    report = {
        "schema": "robotics-teacher/load-eval-v1", "origin": "synthetic",
        "index_sha256": pin, "test_seed": test_seed, "sites": GROUPS,
        "windows": {k: n*WINDOWS_PER_SITE for k, n in GROUPS.items()},
        "context_hours": CONTEXT, "horizon_hours": HORIZON,
        "test_targets": len(test) * HORIZON, "test": scores,
        "sites_beating_daily_mae": wins, "validation_mae_kw": validation_mae,
        "penalty": selected, "weights_sha256": digest(encode(weights)),
    }
    (root / "weights.json").write_bytes(encode(weights))
    (root / "evaluation.json").write_bytes(encode(report))
    return report


def evaluate(output=None, *, test_seed=TEST_SEED):
    """Create only synthetic data. Changing the test seed preserves the training data."""
    require(type(test_seed) is int and 0 <= test_seed < 2**32, "invalid test seed")
    if output is None:
        with TemporaryDirectory() as temp:
            return _run(Path(temp), test_seed)
    root = Path(output)
    root.mkdir(exist_ok=False, parents=True)
    return _run(root, test_seed)
