"""Optional independent NumPy least-squares fit to the verified showcase projections."""
import argparse
import json
from pathlib import Path

import numpy as np

from robotics_teacher.common import decode, require
from robotics_teacher.training import read_svm


def evaluate(directory):
    report = decode((directory / "report.json").read_bytes())

    def load(split):
        pin = report["projections"][split]["sha256"]
        rows = read_svm(directory / "bundle", directory / f"{split}.svm", split=split,
                        expected_index=report["index_sha256"], expected_sha256=pin)
        features, labels = zip(*rows)
        matrix = np.column_stack((np.ones(len(features)), np.array(features)))
        require(matrix.shape[1] == 3, "expected two signals and intercept")
        return matrix, np.array(labels)

    x, y = load("train")
    weights, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    require(rank == x.shape[1], "singular feature matrix")
    test_x, test_y = load("test")
    return {"numpy": np.__version__, "train_shape": x.shape, "test_shape": test_x.shape,
            "test_mse": float(np.mean((test_x @ weights - test_y)**2)),
            "train_mean_baseline_test_mse": float(np.mean((test_y - np.mean(y))**2))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(evaluate(parser.parse_args().directory)))
