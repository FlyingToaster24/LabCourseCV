"""Robustness and domain-shift suite (plan, Step 4).

    python -m src.robustness baseline_v1:int8 hasan_m2_full_cosine_batch32_20epochs:int8 prune_std_s50:int8
    python -m src.robustness baseline_v1:keras --corruptions jpeg haze          # only some tests
    python -m src.robustness baseline_v1:int8 --ucmerced D:\\data\\UCMerced_LandUse\\Images
    python -m src.robustness qat_final:int8 --ucmerced <folder> --ucmerced-only   # no NWPU images needed

Every model is given as <exp_id>:<variant> (variant = keras | fp32 | fp16 | dynamic | int8), so the
same models as in results.csv are tested. All models see exactly the same corrupted images.

Synthetic corruptions (3 severities each), applied to the original 256 x 256 tile before the usual
resize to 224 px, so they act on the "sensor" image like the real effect would:

    gaussian_noise      sensor noise                        sigma 8 / 16 / 32 (pixel values 0..255)
    motion_blur         platform motion, jitter             line kernel 5 / 9 / 15 px, random direction
    defocus_blur        optics out of focus                 disk radius 1.5 / 3 / 5 px
    jpeg                lossy downlink                      quality 50 / 30 / 10
    low_light           low sun angle, darker, flatter      contrast x0.8 / 0.6 / 0.4, brightness -25 / -50 / -75
    haze                atmosphere, thin cloud              blend with grey-white (220) at 20 / 40 / 60 %
    downsample          higher altitude, coarser GSD        down by 2 / 3 / 4, back up (bilinear)

Images: a fixed, class-balanced subset of the test split, 50 tiles per class = 2,250 tiles
(data/splits/test_robustness_subset.csv, written on the first run). The clean accuracy is measured
on the same subset, so "drop" = clean - corrupted is a like-for-like number. The noise and blur
direction come from a seeded generator per image, so every run and every model gets identical inputs.

UC Merced (real domain shift: other region, sensor and year): the 19 classes that exist in both
datasets, no retraining. A prediction counts as correct if the 45-way argmax is the mapped NWPU class.
Pass the folder that holds the 21 UC Merced class folders with --ucmerced. --ucmerced-only runs just this
test: the corruption results in results/robustness/ stay as they are, and the new results.csv row repeats the
model's newest corruption numbers (the newest row counts). notebooks/ucmerced_colab.ipynb does it on Colab.

Writes results/robustness/<exp_id>_<variant>.csv (one row per test and severity) and appends one row
per model to results/results.csv with split "robustness": top1 = clean accuracy on the subset,
acc_corruptions_mean = mean over the 21 corrupted settings, acc_ucmerced if --ucmerced was given.
UC Merced accuracy per class goes to results/robustness/ucmerced_per_class.csv.
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import csv
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import yaml

from src.data import DATA_DIR, DEFAULT_DATA_ROOT, load_class_names, load_split
from src.results import RESULTS_CSV, append_row

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "robustness"
SUBSET_CSV = DATA_DIR / "splits" / "test_robustness_subset.csv"
PER_CLASS = 50
SEED = 42

SEVERITIES = {
    "gaussian_noise": [8, 16, 32],
    "motion_blur": [5, 9, 15],
    "defocus_blur": [1.5, 3.0, 5.0],
    "jpeg": [50, 30, 10],
    "low_light": [(0.8, -25), (0.6, -50), (0.4, -75)],
    "haze": [0.2, 0.4, 0.6],
    "downsample": [2, 3, 4],
}

# UC Merced folder name -> NWPU-RESISC45 class (19 shared classes; agricultural and buildings have no match)
UCMERCED_TO_NWPU = {
    "airplane": "airplane", "baseballdiamond": "baseball_diamond", "beach": "beach", "chaparral": "chaparral",
    "denseresidential": "dense_residential", "forest": "forest", "freeway": "freeway",
    "golfcourse": "golf_course", "harbor": "harbor", "intersection": "intersection",
    "mediumresidential": "medium_residential", "mobilehomepark": "mobile_home_park", "overpass": "overpass",
    "parkinglot": "parking_lot", "river": "river", "runway": "runway",
    "sparseresidential": "sparse_residential", "storagetanks": "storage_tank", "tenniscourt": "tennis_court",
}


# ---------------------------------------------------------------- corruptions (uint8 HxWx3 RGB in, uint8 out)

def gaussian_noise(img, sigma, rng):
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def motion_blur(img, length, rng):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    angle = rng.uniform(0, 180)
    rot = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    k /= k.sum()
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def defocus_blur(img, radius, rng):
    r = int(np.ceil(radius))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    k = (x ** 2 + y ** 2 <= radius ** 2).astype(np.float32)
    k /= k.sum()
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def jpeg(img, quality, rng):
    ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]


def low_light(img, params, rng):
    contrast, brightness = params
    x = img.astype(np.float32)
    mean = x.mean(axis=(0, 1), keepdims=True)
    return np.clip((x - mean) * contrast + mean + brightness, 0, 255).astype(np.uint8)


def haze(img, t, rng):
    return np.clip(img.astype(np.float32) * (1 - t) + 220.0 * t, 0, 255).astype(np.uint8)


def downsample(img, factor, rng):
    h, w = img.shape[:2]
    small = cv2.resize(img, (round(w / factor), round(h / factor)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


CORRUPTIONS = {f.__name__: f for f in (gaussian_noise, motion_blur, defocus_blur, jpeg, low_light, haze, downsample)}


# ---------------------------------------------------------------- data

def robustness_subset(per_class: int = PER_CLASS) -> tuple[list[str], list[int]]:
    """50 test tiles per class, fixed (seed 42). Written to data/splits/ on first use so it is visible in git.
    Another per_class (only for quick checks) samples in memory and is never written."""
    if per_class != PER_CLASS:
        paths, labels = load_split("test")
        rng = random.Random(SEED)
        chosen = []
        for c in sorted(set(labels)):
            chosen += sorted(rng.sample([i for i, l in enumerate(labels) if l == c], per_class))
        return [paths[i] for i in chosen], [labels[i] for i in chosen]
    if SUBSET_CSV.exists():
        with open(SUBSET_CSV, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return [r["path"] for r in rows], [int(r["label"]) for r in rows]
    paths, labels = load_split("test")
    names = load_class_names()
    rng = random.Random(SEED)
    chosen = []
    for c in range(len(names)):
        idx = [i for i, l in enumerate(labels) if l == c]
        chosen += sorted(rng.sample(idx, PER_CLASS))
    with open(SUBSET_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "class"])
        for i in chosen:
            w.writerow([paths[i], labels[i], names[labels[i]]])
    return [paths[i] for i in chosen], [labels[i] for i in chosen]


def load_rgb(path: str) -> np.ndarray:
    if path.lower().endswith((".jpg", ".jpeg")):  # same JPEG decoder as src.data
        return tf.io.decode_jpeg(tf.io.read_file(path), channels=3).numpy()
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img[..., ::-1].copy()


def to_model_input(images_256: list[np.ndarray], size: int = 224) -> np.ndarray:
    """Same resize as src.data (tf.image.resize, bilinear with antialias), float32 0..255."""
    out = np.empty((len(images_256), size, size, 3), np.float32)
    for i in range(0, len(images_256), 128):
        batch = np.stack([cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA) if im.shape[:2] != (256, 256)
                          else im for im in images_256[i:i + 128]])
        out[i:i + 128] = tf.clip_by_value(tf.image.resize(batch, (size, size), antialias=True), 0, 255).numpy()
    return out


# ---------------------------------------------------------------- models

def newest_result(exp_id: str, variant: str | None = None, split: str | None = None) -> dict:
    """Newest results.csv row of a run (file order = time order), {} if there is none."""
    if not RESULTS_CSV.exists():
        return {}
    with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["exp_id"] == exp_id
                and variant in (None, r["variant"]) and split in (None, r["split"])]
    return rows[-1] if rows else {}


class Model:
    def __init__(self, spec: str):
        self.exp_id, _, self.variant = spec.partition(":")
        self.variant = self.variant or "keras"
        self.run_dir = REPO_ROOT / "runs" / self.exp_id
        cfg_path = self.run_dir / "config.yaml"
        if cfg_path.exists():
            self.cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        else:  # some runs only have their TFLite file in git
            row = newest_result(self.exp_id)
            self.cfg = {"owner": row.get("owner", ""), "method": row.get("method", "")}
        if self.variant == "keras":
            from src.models import load_model
            self.model = load_model(self.run_dir / "model.keras")
            self.path = self.run_dir / "model.keras"
        else:
            from src.tflite_utils import TFLiteModel
            self.path = self.run_dir / f"model_{self.variant}.tflite"
            self.model = TFLiteModel(self.path, num_threads=os.cpu_count())
        self.img_size = self.cfg["data"]["img_size"] if "data" in self.cfg else self.model.input_shape[1]

    @property
    def name(self) -> str:
        return f"{self.exp_id}:{self.variant}"

    def predict(self, x: np.ndarray, batch: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(x), batch):
            xb = x[i:i + batch]
            out.append(self.model(xb, training=False).numpy() if self.variant == "keras" else self.model.predict(xb))
        return np.concatenate(out).argmax(axis=1)


# ---------------------------------------------------------------- UC Merced

def load_ucmerced(root: Path) -> tuple[list[np.ndarray], list[str]]:
    """Images of the 19 shared classes and the UC Merced class of each."""
    missing = [f for f in UCMERCED_TO_NWPU if not (root / f).is_dir()]
    if missing:
        raise SystemExit(f"{root} must hold the UC Merced class folders, missing: {', '.join(missing)}")
    images, folders = [], []
    for folder in UCMERCED_TO_NWPU:
        files = sorted(p for p in (root / folder).iterdir() if p.suffix.lower() in (".tif", ".tiff", ".png", ".jpg"))
        images += [load_rgb(str(p)) for p in files]
        folders += [folder] * len(files)
    return images, folders


def run_ucmerced(models: list[Model], root: Path, size: int) -> dict[str, dict]:
    """Result row per model name; also updates results/robustness/ucmerced_per_class.csv."""
    names = load_class_names()
    images, folders = load_ucmerced(root)
    print(f"UC Merced: {len(images)} tiles, 19 classes, "
          f"{sum(im.shape[:2] != (256, 256) for im in images)} not 256 x 256 (resized to that first)")
    x = to_model_input(images, size)
    labels = np.array([names.index(UCMERCED_TO_NWPU[f]) for f in folders])
    out, per_class = {}, []
    for m in models:
        pred = m.predict(x)
        acc = float((pred == labels).mean())
        out[m.name] = {"test": "ucmerced", "severity": 0, "param": f"{len(labels)} tiles, 19 classes", "top1": acc}
        print(f"  {'ucmerced':>15}    {m.name:<48} {acc:.4f}")
        for folder, nwpu in UCMERCED_TO_NWPU.items():
            label = names.index(nwpu)
            p = pred[labels == label]
            wrong = np.bincount(p[p != label], minlength=len(names))
            per_class.append({"exp_id": m.exp_id, "variant": m.variant, "ucmerced_class": folder, "nwpu_class": nwpu,
                              "tiles": len(p), "top1": f"{(p == label).mean():.4f}" if len(p) else "",
                              "most_common_error": names[int(wrong.argmax())] if wrong.any() else "",
                              "error_count": int(wrong.max())})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "ucmerced_per_class.csv"
    kept = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            kept = [r for r in csv.DictReader(f) if f"{r['exp_id']}:{r['variant']}" not in out]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_class[0]))
        w.writeheader()
        w.writerows(kept + per_class)
    return out


def save_ucmerced_only(m: Model, row: dict, log: bool, notes: str) -> None:
    """Replace only the ucmerced line of the model's CSV; log a row that repeats its newest corruption numbers."""
    path = OUT_DIR / f"{m.exp_id}_{m.variant}.csv"
    fields, kept = ["test", "severity", "param", "top1", "drop_pp"], []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            kept = [r for r in csv.DictReader(f) if r["test"] != "ucmerced"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(kept + [{**row, "top1": f"{row['top1']:.4f}", "drop_pp": ""}])
    if not log:
        return
    old = newest_result(m.exp_id, m.variant, "robustness")
    append_row({
        "exp_id": m.exp_id, "owner": m.cfg.get("owner", ""), "method": m.cfg.get("method", ""),
        "variant": m.variant, "split": "robustness", "top1": old.get("top1", ""),
        "size_mb": round(m.path.stat().st_size / 1e6, 3),
        "acc_corruptions_mean": old.get("acc_corruptions_mean", ""), "acc_ucmerced": row["top1"],
        "config": "src.robustness --ucmerced-only, UC Merced, " + row["param"],
        "notes": notes or ("UC Merced added; top1 and acc_corruptions_mean copied from the " + old["date"] + " row"
                           if old else "UC Merced only, no corruption run for this variant"),
    })


# ---------------------------------------------------------------- example figure

def save_examples(data_root: str, rel_path: str, out: Path) -> Path:
    """One tile under every corruption and severity (poster / video figure)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = load_rgb(str(Path(data_root) / rel_path))
    fig, axes = plt.subplots(3, len(CORRUPTIONS) + 1, figsize=(2 * (len(CORRUPTIONS) + 1), 6.4))
    for row in range(3):
        axes[row, 0].imshow(img)
        axes[row, 0].set_ylabel(f"severity {row + 1}", fontsize=9)
        for col, (name, fn) in enumerate(CORRUPTIONS.items(), start=1):
            axes[row, col].imshow(fn(img, SEVERITIES[name][row], np.random.default_rng(SEED)))
            if row == 0:
                axes[row, col].set_title(name.replace("_", " "), fontsize=9)
    axes[0, 0].set_title("clean", fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", help="<exp_id>:<variant>, e.g. baseline_v1:int8")
    ap.add_argument("--examples", metavar="REL_PATH", default=None,
                    help="only draw figures/comparison/corruption_examples.png for this tile, e.g. harbor/harbor_011.jpg")
    ap.add_argument("--corruptions", nargs="+", default=list(CORRUPTIONS), choices=list(CORRUPTIONS))
    ap.add_argument("--ucmerced", default=None, help="folder with the 21 UC Merced class folders")
    ap.add_argument("--ucmerced-only", action="store_true",
                    help="only the UC Merced test (needs --ucmerced, no NWPU images)")
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--no-log", action="store_true", help="do not append to results/results.csv")
    ap.add_argument("--per-class", type=int, default=PER_CLASS, help="tiles per class (other than 50: quick check only)")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    if args.examples:
        print("Wrote", save_examples(args.data_root, args.examples, REPO_ROOT / "figures" / "comparison" / "corruption_examples.png"))
        return
    if not args.models:
        ap.error("give at least one model")
    if args.ucmerced_only and not args.ucmerced:
        ap.error("--ucmerced-only needs --ucmerced <folder>")

    models = [Model(s) for s in args.models]
    sizes = {m.img_size for m in models}
    if len(sizes) != 1:
        raise SystemExit("All models in one call must use the same input size")
    size = sizes.pop()

    if args.ucmerced_only:
        for m, row in zip(models, run_ucmerced(models, Path(args.ucmerced), size).values()):
            save_ucmerced_only(m, row, not args.no_log, args.notes)
        return

    rel, labels = robustness_subset(args.per_class)
    labels = np.array(labels)
    print(f"Loading {len(rel)} test tiles ({args.per_class} per class) ...")
    clean = [load_rgb(str(Path(args.data_root) / p)) for p in rel]

    results = {m.name: [] for m in models}

    def run(test: str, severity, level: int, images):
        x = to_model_input(images, size)
        for m in models:
            t0 = time.perf_counter()
            acc = float((m.predict(x) == labels[: len(x)]).mean())
            results[m.name].append({"test": test, "severity": level, "param": json.dumps(severity), "top1": acc})
            print(f"  {test:>15} s{level} ({severity}) {m.name:<48} {acc:.4f}  [{time.perf_counter() - t0:.0f} s]")

    run("clean", None, 0, clean)
    for name in args.corruptions:
        fn = CORRUPTIONS[name]
        for level, sev in enumerate(SEVERITIES[name], start=1):
            imgs = [fn(im, sev, np.random.default_rng(SEED * 1000 + i)) for i, im in enumerate(clean)]
            run(name, sev, level, imgs)

    acc_uc = {}
    if args.ucmerced:
        for name, row in run_ucmerced(models, Path(args.ucmerced), size).items():
            results[name].append(row)
            acc_uc[name] = row["top1"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for m in models:
        rows = results[m.name]
        clean_acc = rows[0]["top1"]
        corrupted = [r["top1"] for r in rows if r["test"] not in ("clean", "ucmerced")]
        with open(OUT_DIR / f"{m.exp_id}_{m.variant}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["test", "severity", "param", "top1", "drop_pp"])
            w.writeheader()
            for r in rows:
                w.writerow({**r, "top1": f"{r['top1']:.4f}",
                            "drop_pp": "" if r["test"] == "ucmerced" else f"{100 * (clean_acc - r['top1']):.2f}"})
        mean_c = float(np.mean(corrupted)) if corrupted else None
        print(f"{m.name}: clean {clean_acc:.4f}, mean corrupted {mean_c if mean_c is None else round(mean_c, 4)}"
              + (f", UC Merced {acc_uc[m.name]:.4f}" if m.name in acc_uc else ""))
        if not args.no_log and len(args.corruptions) == len(CORRUPTIONS) and args.per_class == PER_CLASS:
            append_row({
                "exp_id": m.exp_id, "owner": m.cfg.get("owner", ""), "method": m.cfg.get("method", ""),
                "variant": m.variant, "split": "robustness", "top1": clean_acc,
                "size_mb": round(m.path.stat().st_size / 1e6, 3),
                "acc_corruptions_mean": mean_c, "acc_ucmerced": acc_uc.get(m.name),
                "config": f"src.robustness, {len(rel)}-tile test subset, 7 corruptions x 3 severities",
                "notes": args.notes or "top1 = clean accuracy on the robustness subset",
            })


if __name__ == "__main__":
    main()
