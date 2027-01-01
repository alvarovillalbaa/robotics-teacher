"""Local CLI. The exit code indicates whether the whole operation succeeded."""
import argparse
import csv
import json
from pathlib import Path
import sys
import wave
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from .common import digest
from .compiler import build, export_model_data, verify
from .demo import demo
from .exports import adapt


def main():
    parser = argparse.ArgumentParser(description="Compile an explicitly authorized release locally.")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("demo", help="create synthetic sources").add_argument("path", type=Path)
    adapter = commands.add_parser("adapt", help="prepare reviewed Memory or Workbench data")
    adapter.add_argument("export", type=Path)
    adapter.add_argument("destination", type=Path)
    adapter.add_argument("--consent", action="store_true", required=True)
    adapter.add_argument("--license", required=True)
    adapter.add_argument("--group", required=True)
    adapter.add_argument("--include-media", action="store_true")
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
    args = parser.parse_args()
    try:
        if args.action == "demo":
            result = demo(args.path)
        elif args.action == "adapt":
            result = adapt(args.export, args.destination, consent=args.consent, license=args.license,
                           group=args.group, include_media=args.include_media)
        elif args.action == "fingerprint":
            result = {"sha256": digest(args.path.read_bytes())}
        elif args.action == "build":
            result = build(args.manifest, args.destination)
        elif args.action == "verify":
            result = verify(args.bundle, args.expected_sha256)
        else:
            result = export_model_data(args.bundle, args.destination)
        print(json.dumps(result, indent=2, sort_keys=True))
    except (ValueError, KeyError, TypeError, OSError, EOFError, OverflowError, csv.Error,
            BadZipFile, ParseError, wave.Error, RuntimeError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
