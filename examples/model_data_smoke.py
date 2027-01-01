"""Optional endpoint check for the two synthetic text groups only."""
from pathlib import Path
import argparse

from model_data.ingest import ingest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("sha256")
    args = cli.parse_args()
    result = ingest(args.input.read_bytes(), expected_sha256=args.sha256, licenses=["authored"],
                    min_chars=1, max_chars=4096,
                    policy={"equivalence": "normalized_exact", "seed": 42,
                            "group_counts": {"train": 1, "validation": 0, "test": 1}})
    print(result["schema"], {k: v["ids"] for k, v in result["corpora"].items()})
