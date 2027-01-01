"""Fit a one-dimensional action to synthetic observations.

Run as python -m examples.fit_scalar BUNDLE. No device I/O.
"""
import argparse
import json
from statistics import fmean, linear_regression

from robotics_teacher import samples


def fit(path):
    observations, actions = [], []
    for row in samples(path, "behavior_cloning"):
        x, y = row["observation"], row["action"]
        if not (type(x) is list and type(y) is list and len(x) == len(y) == 1
                and type(x[0]) in (float, int) and type(y[0]) in (float, int)):
            raise ValueError("this smoke test requires scalar vectors")
        observations.append(x[0])
        actions.append(y[0])
    slope, bias = linear_regression(observations, actions)
    loss = fmean((slope * x + bias - y)**2 for x, y in zip(observations, actions))
    return {"train_rows": len(actions), "slope": slope, "bias": bias, "train_mse": loss}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle")
    print(json.dumps(fit(cli.parse_args().bundle)))
