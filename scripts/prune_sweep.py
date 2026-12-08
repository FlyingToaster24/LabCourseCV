"""M4 sparsity sweep: prune -> evaluate -> export (fp32, int8) -> evaluate TFLite, for each sparsity.

    python scripts/prune_sweep.py --baseline                       # standard policy, 30/50/70/80 %, val only
    python scripts/prune_sweep.py --policy xnnpack                 # 1x1 convs only (sparse TFLite)
    python scripts/prune_sweep.py --sparsities 0.5 0.8 --test      # finished settings, adds test rows
    python scripts/prune_sweep.py --check                          # tiny end-to-end check, nothing logged

--baseline re-measures baseline_v1 (fp32, int8) on the same machine first: its rows from 28 Nov
have no gzipped size, and latencies are only comparable from one machine type. Once is enough.

Run names: prune_std_s30, prune_std_s50, ... and prune_xnn_s30, ... (the figure script reads the
policy and sparsity from these names). Needs runs/baseline_v1/ (copy it from the NAS).
Afterwards: python -m src.plot_pruning  ->  figures/pruning/
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SHORT = {"standard": "std", "xnnpack": "xnn"}


def run(args: list[str]) -> None:
    print("\n>>> python -m " + " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], cwd=REPO_ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/prune.yaml")
    ap.add_argument("--policy", default="standard", choices=sorted(SHORT))
    ap.add_argument("--sparsities", nargs="+", type=float, default=[0.3, 0.5, 0.7, 0.8])
    ap.add_argument("--variants", nargs="*", default=["fp32", "int8"])
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="extra override for every run, e.g. --set prune.epochs=10")
    ap.add_argument("--test", action="store_true", help="also evaluate on the test set (final settings only)")
    ap.add_argument("--check", action="store_true", help="tiny runs, evaluation on 64 images, nothing logged")
    ap.add_argument("--baseline", action="store_true", help="re-measure the base run's TFLite variants first")
    ap.add_argument("--base-run", default="baseline_v1")
    args = ap.parse_args()

    splits = ["val"] + (["test"] if args.test else [])
    sets = [x for o in args.overrides for x in ("--set", o)]
    if args.baseline and args.variants:
        run(["src.export_tflite", args.base_run, "--variants", *args.variants])
        for v in args.variants:
            run(["src.evaluate", args.base_run, "--split", splits[-1], "--variant", v,
                 *(["--limit", "64"] if args.check else ["--notes", "re-measured as 0 % point of the pruning sweep"])])
    for s in args.sparsities:
        exp_id = f"prune_{SHORT[args.policy]}_s{round(s * 100)}"
        run(["src.prune", args.config, "--set", f"prune.policy={args.policy}", "--set", f"prune.sparsity={s}",
             "--set", f"exp_id={exp_id}", "--set", f"prune.base_run={args.base_run}", *sets,
             *(["--quick", "--overwrite"] if args.check else [])])
        if args.check:
            exp_id += "_quick"
        summary = json.loads((REPO_ROOT / "runs" / exp_id / "train_summary.json").read_text(encoding="utf-8"))
        notes = (f"{args.policy} pruning {s:.0%} from {summary['base_run']}, "
                 f"{summary['nonzero_params'] / 1e6:.2f}M non-zero weights")
        log = ["--limit", "64"] if args.check else ["--notes", notes]

        for split in splits:
            run(["src.evaluate", exp_id, "--split", split, *log])
        if args.variants:
            run(["src.export_tflite", exp_id, "--variants", *args.variants])
            for v in args.variants:
                run(["src.evaluate", exp_id, "--split", splits[-1], "--variant", v, *log])

    if args.check:
        print("\nCheck passed: every step works (runs/prune_*_quick/). Nothing was logged.")
    else:
        run(["src.plot_pruning", "--split", splits[-1]])
        print("\nDone. New rows in results/results.csv, figure in figures/pruning/. Commit and push both.")


if __name__ == "__main__":
    main()
