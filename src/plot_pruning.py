"""M4 figure: accuracy, gzipped size and latency against sparsity, from results/results.csv.

    python -m src.plot_pruning                  # validation rows
    python -m src.plot_pruning --split test

Uses the rows of runs named prune_<std|xnn>_s<percent> (see scripts/prune_sweep.py) and the base
run as the 0 % point. If an experiment was logged more than once, the newest row counts.
Latency only comes from rows whose notes contain --machine, so one figure never mixes machines. The default
is the session that timed the whole sweep; later rows re-timed only some of these models on another machine.
Writes figures/pruning/pruning_<split>.png and the plotted numbers as pruning_<split>.csv.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from src.plots import INK, INK_2, TRAIN, VAL  # importing src.plots also sets the shared plot style
from src.results import RESULTS_CSV

REPO_ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile(r"^prune_(std|xnn)_s(\d+)$")
POLICIES = {"std": ("standard (all layers)", TRAIN), "xnn": ("XNNPACK (1x1 convs)", VAL)}


def collect(path: Path, split: str, base: str, machine: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    latest = {(r["exp_id"], r["variant"]): r for r in rows}  # file order = time order
    timed = {(r["exp_id"], r["variant"]): float(r["latency_pc_ms"]) for r in rows
             if r["latency_pc_ms"] and machine.lower() in r["notes"].lower()}
    points = []
    for (exp_id, variant), r in latest.items():
        m = NAME.match(exp_id)
        if m:
            policies, sparsity = [m.group(1)], int(m.group(2))
        elif exp_id == base:
            policies, sparsity = list(POLICIES), 0
        else:
            continue
        num = lambda k: float(r[k]) if r.get(k) else None
        for policy in policies:
            points.append({"policy": policy, "sparsity": sparsity, "variant": variant, "exp_id": exp_id,
                           "top1": num("top1"), "size_gzip_mb": num("size_gzip_mb"),
                           "size_mb": num("size_mb"), "latency_pc_ms": timed.get((exp_id, variant))})
    return sorted(points, key=lambda p: (p["policy"], p["variant"], p["sparsity"]))


def series(points, policy, variant, key):
    sel = [p for p in points if p["policy"] == policy and p["variant"] == variant and p[key] is not None]
    return [p["sparsity"] for p in sel], [p[key] for p in sel]


def plot(points: list[dict], out: Path, split: str) -> Path:
    panels = [("top1", "Top-1 accuracy"), ("size_gzip_mb", "Model file, gzipped (MB)"),
              ("latency_pc_ms", "Latency, CPU, 1 thread (ms)")]
    used = [pol for pol in POLICIES if any(p["policy"] == pol and p["sparsity"] for p in points)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (key, title) in zip(axes, panels):
        for policy in used:
            label, color = POLICIES[policy]
            for variant, style, marker in [("fp32", "-", "o"), ("int8", "--", "s")]:
                x, y = series(points, policy, variant, key)
                if len(x) > 1:
                    ax.plot(x, y, style, color=color, lw=2, marker=marker, ms=4.5,
                            label=f"{label}, {variant.upper()}")
        for variant in ("fp32", "int8"):  # the shared 0 % point, drawn once
            x, y = series(points, used[0], variant, key)
            if x and x[0] == 0:
                ax.plot(0, y[0], "o", color=INK, ms=6, zorder=3, label="baseline" if variant == "fp32" else None)
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.set_xlabel("Sparsity of the pruned layers (%)")
        ax.set_xticks([0, 30, 50, 70, 80])
    axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=1))
    handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, handlelength=4.5, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.01, 0.99, f"{split} set, 0 % = unpruned baseline", color=INK_2, fontsize=9, va="top")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--base", default="baseline_v1", help="run used as the 0 % point")
    ap.add_argument("--machine", default="MacBook Air", help="only latency rows whose notes contain this text")
    ap.add_argument("--results", default=str(RESULTS_CSV))
    ap.add_argument("--out", default=str(REPO_ROOT / "figures" / "pruning"))
    args = ap.parse_args()

    points = collect(Path(args.results), args.split, args.base, args.machine)
    if not any(p["sparsity"] for p in points):
        raise SystemExit(f"No pruning rows for split {args.split!r} in {args.results}. Run scripts/prune_sweep.py first.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"pruning_{args.split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(points[0]))
        w.writeheader()
        w.writerows(points)
    print(f"Wrote {plot(points, out / f'pruning_{args.split}.png', args.split)}")


if __name__ == "__main__":
    main()
