"""Failure-case figure: example misclassified test tiles for the most confused class pairs.

    python -m src.failure_cases hasan_m2_full_cosine_batch32_20epochs --variant int8
    python -m src.failure_cases final_v1 --variant int8 --pairs 5 --examples 4

Reads runs/<exp_id>/eval/<variant>_test_preds.npz (written by src.evaluate, same order as
data/splits/test.csv) and the test images. Each row is one confused pair (true -> predicted): a
correctly classified tile of the predicted class for reference, then misclassified tiles with the
model's confidence. Writes figures/<exp_id>/failure_cases_<variant>_test.png and a CSV with the pairs.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data import DEFAULT_DATA_ROOT, load_class_names, load_split
from src.plots import INK, INK_2, VAL

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp_id")
    ap.add_argument("--variant", default="int8")
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--examples", type=int, default=4)
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--name", default=None, help="model name in the title (default: exp_id)")
    args = ap.parse_args()

    run_dir = REPO_ROOT / "runs" / args.exp_id
    preds = np.load(run_dir / "eval" / f"{args.variant}_test_preds.npz")
    labels, probs = preds["labels"], preds["probs"].astype(np.float32)
    pred = probs.argmax(1)
    names = load_class_names()
    paths, split_labels = load_split("test")
    assert np.array_equal(np.array(split_labels), labels), "predictions are not in test.csv order"

    n = len(names)
    cm = np.zeros((n, n), int)
    np.add.at(cm, (labels, pred), 1)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.dstack(np.unravel_index(np.argsort(-off, axis=None), off.shape))[0][: args.pairs]

    out_dir = REPO_ROOT / "figures" / args.exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"failure_pairs_{args.variant}_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true_class", "predicted_class", "count", "share_of_true_class", "reverse_count"])
        for t, p in order:
            w.writerow([names[t], names[p], off[t, p], f"{off[t, p] / cm[t].sum():.4f}", off[p, t]])

    cols = args.examples + 1
    fig, axes = plt.subplots(len(order), cols, figsize=(2.0 * cols, 2.25 * len(order)))
    for row, (t, p) in enumerate(order):
        wrong = np.where((labels == t) & (pred == p))[0]
        wrong = wrong[np.argsort(-probs[wrong, p])][: args.examples]  # most confident mistakes first
        right = np.where((labels == p) & (pred == p))[0]
        ref = right[np.argmax(probs[right, p])] if len(right) else None
        cells = [("ref", ref)] + [("wrong", i) for i in wrong]
        for col in range(cols):
            ax = axes[row, col]
            ax.axis("off")
            if col >= len(cells) or cells[col][1] is None:
                continue
            kind, i = cells[col]
            ax.imshow(plt.imread(str(Path(args.data_root) / paths[i])))
            if kind == "ref":
                ax.set_title(f"a real '{names[p]}'", fontsize=7.5, color=INK_2)
            else:
                ax.set_title(f"{names[t]} → {names[p]}\n{probs[i, p]:.0%} sure", fontsize=7.5, color=INK)
                for s in ax.spines.values():
                    s.set_visible(True)
                    s.set_edgecolor(VAL)
                    s.set_linewidth(2.5)
                ax.axis("on")
                ax.set_xticks([])
                ax.set_yticks([])
        axes[row, 0].text(-0.08, 0.5, f"{off[t, p]} of {cm[t].sum()}", transform=axes[row, 0].transAxes,
                          rotation=90, ha="right", va="center", fontsize=8, color=INK_2)
    acc = np.trace(cm) / cm.sum()
    fig.suptitle(f"Most frequent mistakes, {args.name or args.exp_id} ({args.variant.upper()}, test top-1 {acc:.1%})",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    out = out_dir / f"failure_cases_{args.variant}_test.png"
    fig.savefig(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
