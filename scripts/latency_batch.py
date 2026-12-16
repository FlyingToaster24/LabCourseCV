"""Measure the latency of many TFLite files in one go, on one machine, and log it to results.csv.

Replaces the PC-pool step: what makes latencies comparable is that every model is timed on the
same machine in the same session, with the protocol of src/benchmark_latency.py (batch 1,
1 thread, 50 warm-up runs, median of 200). Needs only numpy, pyyaml and a TFLite interpreter
(ai-edge-litert or tensorflow), no dataset and no GPU.

    python scripts/latency_batch.py                         # every runs/*/model_{fp32,int8}.tflite
    python scripts/latency_batch.py baseline_v1 prune_std_s50 prune_xnn_s70
    python scripts/latency_batch.py --variants int8 --machine "MacBook Air M-series, Linux VM"

For each model it copies the accuracy columns of the newest results.csv row of the same
(exp_id, variant, split) and appends a new row with latency_pc_ms filled in, so tables and
figures (newest row counts) pick it up. Models without an accuracy row are only printed.
Also writes results/latency_<machine-tag>.json with the full timing details.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.benchmark_latency import benchmark  # noqa: E402
from src.results import RESULTS_CSV, append_row  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp_ids", nargs="*", help="runs to time (default: every run with TFLite files)")
    ap.add_argument("--variants", nargs="+", default=["fp32", "int8"])
    ap.add_argument("--split", default=None, help="accuracy row to copy (default: test if it exists, else val)")
    ap.add_argument("--machine", default=platform.node(), help="written to the notes of every row")
    ap.add_argument("--no-log", action="store_true", help="only print and write the JSON")
    ap.add_argument("--repeats", type=int, default=1,
                    help="rounds over all models (interleaved); the logged value is the median of the round "
                         "medians. Use 5 or more on shared or noisy machines (cloud VMs, laptops on battery)")
    args = ap.parse_args()

    runs = args.exp_ids or sorted(p.name for p in (REPO_ROOT / "runs").iterdir()
                                  if any(p.glob("model_*.tflite")) and not p.name.endswith("_quick"))
    with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    newest = {(r["exp_id"], r["variant"], r["split"]): r for r in rows}  # file order = time order

    import statistics
    models = [(e, v) for e in runs for v in args.variants if (REPO_ROOT / "runs" / e / f"model_{v}.tflite").exists()]
    rounds = {m: [] for m in models}
    for i in range(args.repeats):  # interleaved, so a slow phase of the machine hits every model alike
        for exp_id, v in models:
            rounds[(exp_id, v)].append(benchmark(REPO_ROOT / "runs" / exp_id / f"model_{v}.tflite"))
        if args.repeats > 1:
            print(f"round {i + 1}/{args.repeats} done")

    details = []
    for exp_id in runs:
        for v in args.variants:
            if (exp_id, v) not in rounds:
                continue
            path = REPO_ROOT / "runs" / exp_id / f"model_{v}.tflite"
            res = dict(rounds[(exp_id, v)][-1])
            medians = [r["median_ms"] for r in rounds[(exp_id, v)]]
            res["median_ms"] = round(statistics.median(medians), 3)
            res["round_medians_ms"] = medians
            res["model"] = f"runs/{exp_id}/{path.name}"
            details.append({"exp_id": exp_id, "variant": v, **res})
            splits = [args.split] if args.split else ["test", "val"]
            logged = []
            for split in splits:
                src = newest.get((exp_id, v, split))
                if not src or args.no_log:
                    continue
                row = {k: src[k] for k in ("exp_id", "owner", "method", "variant", "split", "top1", "top5",
                                           "macro_f1", "params", "size_mb", "size_gzip_mb", "config")}
                row["latency_pc_ms"] = res["median_ms"]
                row["notes"] = (f"latency only, measured on {args.machine} ({res['system']}, 1 thread"
                                + (f", median of {args.repeats} interleaved rounds" if args.repeats > 1 else "") + "); "
                                f"accuracy copied from the {src['date']} row")
                append_row(row)
                logged.append(split)
            print(f"{exp_id:>16} {v:>5}  {res['median_ms']:7.3f} ms  (p90 {res['p90_ms']:.3f})"
                  + (f"  -> logged for {', '.join(logged)}" if logged
                     else "  (not logged: --no-log)" if args.no_log else "  (no accuracy row, not logged)"))

    tag = re.sub(r"[^a-z0-9]+", "-", args.machine.lower()).strip("-") or "machine"
    out = REPO_ROOT / "results" / f"latency_{tag}.json"
    out.write_text(json.dumps({"machine": args.machine, "results": details}, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
