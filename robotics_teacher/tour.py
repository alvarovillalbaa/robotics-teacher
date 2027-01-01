"""Interactive offline exercises on fresh synthetic data only."""
import json
from pathlib import Path
import tempfile

from .common import decode, encode
from .compiler import build
from .demo import demo
from .evaluation import evaluate
from .review import inspect


def tour(ask=input, show=print):
    """No browser, server, input files or credentials needed."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        demo(root / "fixture")
        manifest = root / "fixture/release.json"
        bundle = root / "bundle"
        report = build(manifest, bundle)
        tables = sorted(report["rows"])
        show("ROBOTICS TEACHER    /    Synthetic data lab")
        show(f"{report['sources']} sources · {sum(report['rows'].values())} examples · "
             "11 recipes · 3 partitions")
        while True:
            show("\n1  Trace one training row    2  Test a consent withdrawal")
            show("3  Compare CPU forecasts    4  Check a time-aligned annotation    q  Quit")
            try:
                choice = ask("Choose > ").strip().lower()
                if choice in {"q", "quit", "exit"}:
                    return
                if choice == "1":
                    for i, table in enumerate(tables, 1):
                        show(f"{i:2}  {table}   ({report['rows'][table]} rows)")
                    num = ask("Table number > ").strip()
                    if num not in {str(n) for n in range(1, len(tables)+1)}:
                        show("Choose a listed number.")
                        continue
                    table = tables[int(num)-1]
                    n = report["rows"][table]
                    ordinal = ask(f"Row [0–{n-1}, Enter for 0] > ").strip() or "0"
                    if ordinal not in {str(i) for i in range(n)}:
                        show("Row outside the selected table.")
                        continue
                    view = inspect(bundle, table=table, row=int(ordinal), manifest=manifest)
                    show(json.dumps(view["sample"], indent=2))
                elif choice == "2":
                    cfg = decode(manifest.read_bytes())
                    show("  ".join(s["id"] for s in cfg["sources"]))
                    key = ask("Revoke consent for source > ").strip()
                    selected = next((s for s in cfg["sources"] if s["id"] == key), None)
                    if selected is None:
                        show("Unknown source.")
                        continue
                    selected["consent"] = False
                    changed = manifest.with_name("withdrawn.json")
                    changed.write_bytes(encode(cfg))
                    result = inspect(changed)
                    show(f"Release blocked. {result['rejected'][0]['reason']}.")
                    show("The original fixture is unchanged. Existing exports need separate withdrawal.")
                elif choice == "3":
                    seed = ask("Test seed [0–999999, Enter for 271828] > ").strip() or "271828"
                    if not (seed.isascii() and seed.isdigit() and len(seed) <= 6):
                        show("Use up to six digits.")
                        continue
                    scores = evaluate(test_seed=int(seed))["test"]
                    show("Unseen sites · test MAE in kW · smaller is better")
                    high = max(v["mae_kw"] for v in scores.values())
                    for method, result in scores.items():
                        mae = result["mae_kw"]
                        show(f"{method:20} {mae:6.3f}  " + "#" * round(32 * mae / high))
                elif choice == "4":
                    sample = inspect(bundle, table="test/midtraining/temporal_alignment.jsonl",
                                     manifest=manifest)["sample"]
                    row = sample["row"]
                    show(f"{sample['original']['path']}   [{row['start_s']}, {row['stop_s']}) seconds")
                    show(f"Supplied annotation · {row['text']}    Media SHA-256 · {row['asset']['sha256']}")
                else:
                    show("Select 1–4 or q.")
            except (EOFError, KeyboardInterrupt):
                return
