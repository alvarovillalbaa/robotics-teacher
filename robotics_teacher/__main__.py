"""Local CLI. The exit code indicates whether the whole operation succeeded."""
import argparse
import json
from pathlib import Path
import sys

from .common import file_digest
from .compiler import build, export_model_data, verify
from .demo import demo
from .evaluation import evaluate, TEST_SEED
from .exports import adapt
from .contracts import ORIGINS
from .showcase import showcase
from .training import export_svm, export_chat
from .splits import SPLITS
from .tour import tour
from .versions import compare
from .review import ADMISSION_ERRORS, inspect


def main():
    parser = argparse.ArgumentParser(description="Compile an explicitly authorized release locally.")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("demo", help="create synthetic sources").add_argument("path", type=Path)
    commands.add_parser("tour", help="explore synthetic examples in this terminal")
    versions = commands.add_parser("compare", help="check for split drift between verified bundles")
    versions.add_argument("previous", type=Path)
    versions.add_argument("current", type=Path)
    versions.add_argument("--previous-pin")
    versions.add_argument("--current-pin")
    evaluation = commands.add_parser("evaluate", help="compare load forecasts on unseen synthetic sites")
    evaluation.add_argument("--test-seed", type=int, default=TEST_SEED)
    evaluation.add_argument("--output", type=Path, help="keep generated data in a new directory")
    exercise = commands.add_parser("showcase", help="run a deterministic CPU training and holdout demo")
    exercise.add_argument("--output", type=Path, help="keep demo files in a new directory")
    exercise.add_argument("--pdf", action="store_true", help="also exercise the optional pdf extra")
    chat = commands.add_parser("export-chat", help="round-trip role/content messages to chat JSONL")
    chat.add_argument("bundle", type=Path)
    chat.add_argument("destination", type=Path)
    chat.add_argument("--split", choices=SPLITS, default="train")
    chat.add_argument("--phase", choices=("midtraining", "posttraining"), default="posttraining")
    chat.add_argument("--expected-sha256")
    projection = commands.add_parser("export-svm", help="verified LIBSVM regression export of one BC split")
    projection.add_argument("bundle", type=Path)
    projection.add_argument("destination", type=Path)
    projection.add_argument("--split", choices=SPLITS, default="train")
    projection.add_argument("--expected-sha256")
    adapter = commands.add_parser("adapt", help="prepare reviewed Memory or Workbench data")
    adapter.add_argument("export", type=Path)
    adapter.add_argument("destination", type=Path)
    adapter.add_argument("--consent", action="store_true", required=True)
    adapter.add_argument("--license", required=True)
    adapter.add_argument("--group", required=True)
    adapter.add_argument("--include-media", action="store_true")
    adapter.add_argument("--origin", choices=ORIGINS, default="unspecified")
    review = commands.add_parser("inspect", help="preview a manifest or trace a verified bundle")
    review.add_argument("path", type=Path)
    review.add_argument("--table", help="exact table path in the index")
    review.add_argument("--row", type=int, default=0, help="zero-based ordinal")
    review.add_argument("--manifest", type=Path, help="check original source on a bundle probe")
    review.add_argument("--expected-sha256")
    commands.add_parser("fingerprint", help="pin one file").add_argument("path", type=Path)
    compile_cmd = commands.add_parser("build", help="compile a new bundle")
    compile_cmd.add_argument("manifest", type=Path)
    compile_cmd.add_argument("destination", type=Path)
    check = commands.add_parser("verify", help="validate a compiled bundle")
    check.add_argument("bundle", type=Path)
    check.add_argument("--expected-sha256")
    bridge = commands.add_parser("export-model-data", help="export training corpus for model_data.ingest")
    bridge.add_argument("bundle", type=Path)
    bridge.add_argument("destination", type=Path)
    bridge.add_argument("--expected-sha256")
    args = parser.parse_args()
    try:
        if args.action == "tour":
            tour()
            return 0
        if args.action == "compare":
            result = compare(args.previous, args.current, previous_pin=args.previous_pin,
                             current_pin=args.current_pin)
        elif args.action == "demo":
            result = demo(args.path)
        elif args.action == "evaluate":
            result = evaluate(args.output, test_seed=args.test_seed)
        elif args.action == "showcase":
            result = showcase(args.output, pdf=args.pdf)
        elif args.action == "export-chat":
            result = export_chat(args.bundle, args.destination, split=args.split, phase=args.phase,
                                 expected_index=args.expected_sha256)
        elif args.action == "export-svm":
            result = export_svm(args.bundle, args.destination, split=args.split, expected_index=args.expected_sha256)
        elif args.action == "adapt":
            result = adapt(args.export, args.destination, consent=args.consent, license=args.license,
                           group=args.group, include_media=args.include_media, origin=args.origin)
        elif args.action == "inspect":
            result = inspect(args.path, table=args.table, row=args.row, manifest=args.manifest,
                             expected_sha256=args.expected_sha256)
        elif args.action == "fingerprint":
            result = {"sha256": file_digest(args.path)}
        elif args.action == "build":
            result = build(args.manifest, args.destination)
        elif args.action == "verify":
            result = verify(args.bundle, args.expected_sha256)
        else:
            result = export_model_data(args.bundle, args.destination, expected_sha256=args.expected_sha256)
        print(json.dumps(result, indent=2, sort_keys=True))
        if result.get("ok") is False:
            return 2
    except ADMISSION_ERRORS as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
