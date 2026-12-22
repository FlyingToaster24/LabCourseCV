"""Comparison table and poster figures for all models, from results/results.csv (plan, Step 4).

    python -m src.plot_compare                         # test split, latency from any machine (newest row)
    python -m src.plot_compare --machine "cloud"       # latency only from rows whose notes contain "cloud"

Writes figures/comparison/:
    comparison_test.csv          one row per (model, variant): accuracy, sizes, latency, robustness
    device_latency.png           desktop CPU vs on-device latency (only once latency_device_ms rows exist)
    accuracy_vs_latency.png      top-1 vs CPU latency, marker area = file size (the plan's bubble plot)
    quantization.png             M3: test accuracy and file size per TFLite variant
    robustness.png               accuracy per corruption and severity, INT8 deployment candidates
    robustness_m1.png            the same for the M1 augmentation variants vs the baseline
    m1_augmentation.png          validation top-1 per training recipe (baseline, M1 variants, M2, final)
The newest row per (exp_id, variant, split) counts, as everywhere else.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from src.plots import INK, INK_2, TRAIN, VAL  # also sets the shared plot style
from src.results import RESULTS_CSV

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "figures" / "comparison"
AQUA = "#00b894"
GREY = "#8c8c8c"

# exp_id -> (label on the poster, colour). Runs that do not exist yet are skipped.
MODELS = {
    "baseline_v1": ("Baseline", GREY),
    "hasan_m2_full_cosine_batch32_20epochs": ("M2 tuned", TRAIN),
    "prune_std_s50": ("M4 pruned 50 %", VAL),
    "final_v1": ("Final (M1+M2)", AQUA),
    "prune_final_s50": ("Final pruned 50 %", AQUA),
}
M1_MODELS = {  # only in the table and the M1 figures
    "m1_geometric": ("M1 geometric", VAL),
    "m1_geo_photo": ("M1 geo + photometric", VAL),
    "m1_geo_photo_mixup": ("M1 geo + photo + MixUp", VAL),
}
QAT_OF = {"qat_baseline_v1": "baseline_v1", "qat_final": "final_v1", "qat_prune_final_s50": "prune_final_s50"}


def _qat_bases() -> None:
    """A QAT run's base comes from its train_summary.json (qat_final may be based on the M2 model)."""
    import json
    for q in list(QAT_OF):
        p = REPO_ROOT / "runs" / q / "train_summary.json"
        if p.exists():
            base = json.loads(p.read_text(encoding="utf-8")).get("base_run")
            if base in MODELS:
                QAT_OF[q] = base


def _prune_final_base() -> None:
    """prune_final_s50 is the pruned final model; if the M2 model was chosen as final, label and colour it as M2."""
    import yaml
    p = REPO_ROOT / "runs" / "prune_final_s50" / "config.yaml"
    if p.exists():
        base = (yaml.safe_load(p.read_text(encoding="utf-8")).get("prune") or {}).get("base_run")
        if base in MODELS and base != "final_v1":
            MODELS["prune_final_s50"] = (f"{MODELS[base][0]}, pruned 50 %", MODELS[base][1])


_qat_bases()
_prune_final_base()

VARIANTS = ["keras", "fp32", "fp16", "dynamic", "int8"]
MARKERS = {"fp32": "o", "fp16": "D", "dynamic": "^", "int8": "s", "qat": "P"}
VARIANT_LABEL = {"keras": "Keras", "fp32": "FP32", "fp16": "FP16", "dynamic": "dynamic-range INT8",
                 "int8": "full INT8 (PTQ)", "qat": "full INT8 (QAT)"}
LINE_MARKER = {"-": "o", "--": "s", ":": "D"}  # so that line styles also differ in small legends
CORRUPTION_LABEL = {"gaussian_noise": "Sensor noise", "motion_blur": "Motion blur", "defocus_blur": "Defocus blur",
                    "jpeg": "JPEG downlink", "low_light": "Low light", "haze": "Haze", "downsample": "Coarser GSD"}


def load_rows() -> list[dict]:
    with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v):
    return float(v) if v not in (None, "") else None


def table(rows: list[dict], split: str, machine: str | None) -> list[dict]:
    newest = {(r["exp_id"], r["variant"], r["split"]): r for r in rows}
    latency = {}
    for r in rows:  # newest latency per (exp_id, variant), optionally from one machine only
        if r["latency_pc_ms"] and (machine is None or machine.lower() in r["notes"].lower()):
            latency[(r["exp_id"], r["variant"])] = float(r["latency_pc_ms"])
    device = {(r["exp_id"], r["variant"]): float(r["latency_device_ms"]) for r in rows if r["latency_device_ms"]}
    out = []
    names = list(MODELS) + list(M1_MODELS) + list(QAT_OF)
    for exp_id in names:
        for v in VARIANTS:
            r = newest.get((exp_id, v, split))
            if not r:
                continue
            rob = newest.get((exp_id, v, "robustness"), {})
            is_qat = exp_id in QAT_OF
            label = (MODELS[QAT_OF[exp_id]][0] if is_qat else {**MODELS, **M1_MODELS}[exp_id][0])
            out.append({
                "model": label, "exp_id": exp_id, "variant": "qat" if is_qat else v,
                "top1": num(r["top1"]), "top5": num(r["top5"]), "macro_f1": num(r["macro_f1"]),
                "size_mb": num(r["size_mb"]), "size_gzip_mb": num(r["size_gzip_mb"]),
                "latency_ms": latency.get((exp_id, v)), "latency_device_ms": device.get((exp_id, v)),
                "robust_clean": num(rob.get("top1")), "robust_mean": num(rob.get("acc_corruptions_mean")),
                "ucmerced": num(rob.get("acc_ucmerced")),
            })
    return out


def write_table(t: list[dict], path: Path) -> None:
    fields = ["model", "exp_id", "variant", "top1", "top5", "macro_f1", "size_mb", "size_gzip_mb", "latency_ms",
              "latency_device_ms", "robust_clean", "robust_mean", "ucmerced"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in t:
            w.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else ("" if r[k] is None else r[k])) for k in fields})


def colour(r):
    key = QAT_OF.get(r["exp_id"], r["exp_id"])
    return {**MODELS, **M1_MODELS}[key][1]


def spread(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Label positions at least `gap` apart and inside [lo, hi], each as close to its point as possible."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [0.0] * len(ys)
    last = lo - gap
    for i in order:                      # upwards: no overlap, not below lo
        pos[i] = max(ys[i], last + gap, lo)
        last = pos[i]
    nxt = hi + gap
    for i in reversed(order):            # downwards: not above hi, still no overlap
        pos[i] = min(pos[i], nxt - gap, hi)
        nxt = pos[i]
    return pos


def plot_bubbles(t: list[dict], path: Path, split: str, machine: str | None) -> Path | None:
    # FP32 vs INT8 only: FP16 and dynamic-range are in quantization.png (and would crowd the labels)
    pts = [r for r in t if r["variant"] in ("fp32", "int8", "qat") and r["latency_ms"] is not None
           and QAT_OF.get(r["exp_id"], r["exp_id"]) in MODELS]
    if not pts:
        print("No latency rows yet: skipping accuracy_vs_latency.png (run scripts/latency_batch.py first)")
        return None
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    for r in pts:
        ax.scatter(r["latency_ms"], r["top1"], s=60 * r["size_mb"], marker=MARKERS[r["variant"]],
                   color=colour(r), alpha=0.85, edgecolors="white", linewidths=2, zorder=3)
    hi_lat = max(r["latency_ms"] for r in pts)
    ylo = min(0.88, min(r["top1"] for r in pts) - 0.01)
    yhi = max(0.95, max(r["top1"] for r in pts) + 0.01)
    for side in ("right", "left"):  # FP32 labels right of their marker, INT8/QAT labels left
        group = [r for r in pts if (r["variant"] == "fp32") == (side == "right")]
        if not group:
            continue
        pad = (yhi - ylo) * 0.03
        gap = min(max(0.0042, (yhi - ylo) * 0.045), (yhi - ylo - 2 * pad) / max(len(group) - 1, 1))
        ys = spread([r["top1"] for r in group], gap, ylo + pad, yhi - pad)
        for r, y in zip(group, ys):
            dx = hi_lat * (0.06 if side == "right" else -0.05)
            short = {"fp32": "FP32", "int8": "INT8", "qat": "INT8 QAT"}[r["variant"]]
            ax.annotate(f"{r['model']}, {short} · {r['size_mb']:.1f} MB",
                        (r["latency_ms"], r["top1"]), xytext=(r["latency_ms"] + dx, y), textcoords="data",
                        fontsize=7.5, color=INK, va="center", ha="left" if side == "right" else "right",
                        arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.6, shrinkA=2, shrinkB=4,
                                        relpos=(0 if side == "right" else 1, 0.5)))  # from the edge facing the marker
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Latency per tile, CPU, 1 thread (ms)  ← faster")
    ax.set_ylabel(f"Top-1 accuracy ({split} set)")
    lo = min(r["latency_ms"] for r in pts)
    hi = max(r["latency_ms"] for r in pts)
    ax.set_xlim(0, hi * 1.75)
    ax.set_ylim(ylo, yhi)
    ax.axhline(0.90, color=INK_2, lw=1, ls="--")
    ax.text(hi * 1.73, 0.9005, "mission target 90 %", ha="right", va="bottom", color=INK_2, fontsize=8)
    seen, handles = set(), []
    for k, (l, c) in MODELS.items():  # one legend entry per colour (a pruned final model shares its base's colour)
        if c not in seen and any(QAT_OF.get(r["exp_id"], r["exp_id"]) == k for r in pts):
            seen.add(c)
            handles.append(plt.Line2D([], [], ls="", marker="o", color=c, ms=8, label=l))
    handles += [plt.Line2D([], [], ls="", marker=MARKERS[v], color=INK_2, ms=7, label=VARIANT_LABEL[v])
                for v in MARKERS if any(r["variant"] == v for r in pts)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8, ncol=4, frameon=False)
    ax.set_title("Accuracy vs latency (marker area = file size)", loc="left", color=INK, fontsize=12)
    note = "latency: TFLite, batch 1, 1 thread, median of 200 runs (see results.csv notes)" + (f", {machine}" if machine else "")
    fig.text(0.01, 0.005, note, color=INK_2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def device_name(rows: list[dict]) -> str | None:
    """Device of the newest on-device row, from its note "on-device: <device name> (...)"."""
    notes = [r["notes"] for r in rows if r["latency_device_ms"]]
    if not notes:
        return None
    return notes[-1].partition("on-device:")[2].partition(" (")[0].strip() or "device"


def plot_device(rows: list[dict], t: list[dict], path: Path) -> Path | None:
    """Desktop CPU vs on-device latency, one pair of bars per model that was timed on the device."""
    pts = [r for r in t if r["latency_device_ms"] is not None]
    if not pts:
        print("No on-device rows yet: skipping device_latency.png (see deploy/web/benchmark/)")
        return None
    fig, ax = plt.subplots(figsize=(8.2, 0.75 * len(pts) + 1.6))
    y = np.arange(len(pts))[::-1]
    for off, key, c, label in [(0.19, "latency_ms", GREY, "desktop CPU, TFLite"),
                               (-0.19, "latency_device_ms", TRAIN, f"{device_name(rows)}, in the browser")]:
        for i, r in zip(y, pts):
            if r[key] is not None:
                ax.barh(i + off, r[key], height=0.34, color=c, label=label if i == y[0] else None)
                ax.annotate(f"{r[key]:.1f}", (r[key], i + off), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['model']}, {VARIANT_LABEL[r['variant']]}" for r in pts], fontsize=9)
    ax.set_xlabel("Median latency per tile, 1 thread (ms)")
    ax.margins(x=0.1)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_quantization(t: list[dict], path: Path, split: str) -> Path | None:
    models = [k for k in MODELS if any(r["exp_id"] == k and r["variant"] in ("fp16", "dynamic") for r in t)]
    if not models:
        return None
    order = [v for v in ["fp32", "fp16", "dynamic", "int8", "qat"]
             if any(r["variant"] == v and QAT_OF.get(r["exp_id"], r["exp_id"]) in models for r in t)]
    tick = {"fp32": "FP32", "fp16": "FP16", "dynamic": "dynamic\nINT8", "int8": "full INT8\n(PTQ)", "qat": "full INT8\n(QAT)"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    width = 0.8 / len(models)
    for i, exp_id in enumerate(models):
        label, c = MODELS[exp_id]
        qat = next((q for q, b in QAT_OF.items() if b == exp_id), None)
        vals = {r["variant"]: r for r in t if r["exp_id"] == exp_id}
        if qat:
            vals.update({"qat": r for r in t if r["exp_id"] == qat})
        present = [v for v in order if v in vals]
        js = [order.index(v) for v in present]
        acc = [vals[v]["top1"] for v in present]
        axes[0].plot(js, acc, "-o", color=c, lw=2, ms=8, label=label, zorder=3)  # dots: the axis need not start at 0
        for x, y in zip(js, acc):
            axes[0].annotate(f"{y:.1%}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center",
                             fontsize=8, color=INK)
        xs = [j + (i - (len(models) - 1) / 2) * width for j in js]
        sizes = [vals[v]["size_mb"] for v in present]
        axes[1].bar(xs, sizes, width=width * 0.92, color=c, label=label, zorder=2)
        for x, y in zip(xs, sizes):
            axes[1].text(x, y, f"{y:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    for ax, title in [(axes[0], f"Top-1 accuracy ({split} set)"), (axes[1], "TFLite file size (MB)")]:
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([tick[v] for v in order])
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0.88, 0.95)
    axes[0].set_xlim(-0.4, len(order) - 0.6)
    axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    axes[1].axhline(5, color=INK_2, lw=1, ls="--")
    axes[1].text(len(order) - 0.55, 5.1, "flight target 5 MB", ha="right", va="bottom", color=INK_2, fontsize=8)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def robustness_entries() -> list[tuple]:
    """(exp_id, variant, label, colour, linestyle) for the main robustness figure: INT8 deployment candidates."""
    rdir = REPO_ROOT / "results" / "robustness"
    have = lambda e, v: (rdir / f"{e}_{v}.csv").exists()
    if have("final_v1", "int8") or have("prune_final_s50", "int8"):
        final_base = QAT_OF.get("qat_final", "final_v1")
        cand = [("baseline_v1", "int8", "Baseline", GREY, "-"),
                ("hasan_m2_full_cosine_batch32_20epochs", "int8", "M2 tuned", TRAIN, "-"),
                ("final_v1", "int8", "Final (M1+M2)", AQUA, "-"),
                ("prune_final_s50", "int8", MODELS["prune_final_s50"][0], MODELS["prune_final_s50"][1], "--"),
                ("qat_final", "int8", f"{MODELS.get(final_base, ('Final',))[0]}, QAT", MODELS.get(final_base, ('', AQUA))[1], ":")]
    else:
        cand = [("baseline_v1", "int8", "Baseline", GREY, "-"),
                ("hasan_m2_full_cosine_batch32_20epochs", "int8", "M2 tuned", TRAIN, "-"),
                ("prune_std_s50", "int8", "M4 pruned 50 %", VAL, "-")]
    return [c for c in cand if have(c[0], c[1])]


def m1_entries() -> list[tuple]:
    rdir = REPO_ROOT / "results" / "robustness"
    cand = [("baseline_v1", "fp32", "Baseline (no augmentation)", GREY, "-")]
    cand += [(e, "keras", l, c, ls) for (e, (l, c)), ls in zip(M1_MODELS.items(), ["-", "--", ":"])]
    return [c for c in cand if (rdir / f"{c[0]}_{c[1]}.csv").exists()]


def plot_robustness(path: Path, entries: list[tuple], note: str) -> Path | None:
    if len(entries) < 2:
        return None
    tests = list(CORRUPTION_LABEL)
    fig, axes = plt.subplots(1, len(tests), figsize=(14, 3.4), sharey=True)
    for exp_id, v, label, c, ls in entries:
        rows = list(csv.DictReader(open(REPO_ROOT / "results" / "robustness" / f"{exp_id}_{v}.csv", encoding="utf-8")))
        clean = float(next(r["top1"] for r in rows if r["test"] == "clean"))
        for ax, test in zip(axes, tests):
            sev = sorted((int(r["severity"]), float(r["top1"])) for r in rows if r["test"] == test)
            if sev:
                ax.plot([0] + [s for s, _ in sev], [clean] + [a for _, a in sev], ls=ls, marker=LINE_MARKER[ls], color=c,
                        lw=2, ms=4.5, label=label if ax is axes[0] else None)
    for ax, test in zip(axes, tests):
        ax.set_title(CORRUPTION_LABEL[test], loc="left", color=INK, fontsize=10)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["clean", "1", "2", "3"], fontsize=8)
    axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("Top-1 accuracy")
    fig.supxlabel("Severity", fontsize=9, color=INK_2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=9, handlelength=4.5, bbox_to_anchor=(0.5, -0.1))
    fig.text(0.01, 1.0, note, color=INK_2, fontsize=8, va="bottom")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_m1(rows: list[dict], path: Path) -> Path | None:
    """Validation top-1 of every training recipe: what M1 augmentation and M2 tuning each add."""
    newest = {(r["exp_id"], r["variant"], r["split"]): r for r in rows}
    order = [("baseline_v1", "Baseline (constant LR, early stop)", GREY),
             *[(e, l, c) for e, (l, c) in M1_MODELS.items()],
             ("hasan_m2_full_cosine_batch32_20epochs", "M2 tuned (cosine, full schedule)", TRAIN),
             ("final_v1", "Final: M2 recipe + best M1", AQUA)]
    pts = [(l, c, float(newest[(e, "keras", "val")]["top1"])) for e, l, c in order if (e, "keras", "val") in newest]
    if len(pts) < 2 or not any(e in M1_MODELS for e, _, _ in order if (e, "keras", "val") in newest):
        return None
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(pts) + 1.2))
    base = pts[0][2]
    for i, (l, c, v) in enumerate(pts):
        y = len(pts) - 1 - i
        ax.plot([base, v], [y, y], color=c, lw=2, alpha=0.5)
        ax.plot(v, y, "o", color=c, ms=9, zorder=3)
        ax.text(v + 0.0015, y, f"{v:.2%}", va="center", fontsize=8.5, color=INK)
    ax.axvline(base, color=INK_2, lw=1, ls="--")
    ax.set_yticks(range(len(pts)))
    ax.set_yticklabels([p[0] for p in pts][::-1], fontsize=9)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.01))
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    lo = min(p[2] for p in pts)
    hi = max(p[2] for p in pts)
    ax.set_xlim(lo - 0.006, hi + 0.012)
    ax.set_title("Validation top-1 per training recipe (6,300 tiles)", loc="left", color=INK, fontsize=12)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--machine", default=None, help="only latency rows whose notes contain this text")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    t = table(rows, args.split, args.machine)
    write_table(t, OUT / f"comparison_{args.split}.csv")
    made = [OUT / f"comparison_{args.split}.csv",
            plot_bubbles(t, OUT / "accuracy_vs_latency.png", args.split, args.machine),
            plot_device(rows, t, OUT / "device_latency.png"),
            plot_quantization(t, OUT / "quantization.png", args.split),
            plot_robustness(OUT / "robustness.png", robustness_entries(),
                            "INT8 models, 2,250 test tiles (50 per class), same corrupted images for every model"),
            plot_robustness(OUT / "robustness_m1.png", m1_entries(),
                            "Effect of augmentation (M1): float models, same 2,250 corrupted test tiles"),
            plot_m1(rows, OUT / "m1_augmentation.png")]
    for p in made:
        if p:
            print(f"Wrote {p}")


if __name__ == "__main__":
    main()
