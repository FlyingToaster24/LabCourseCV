"""Put a model into the browser demo (deploy/web/) and record the PC's predictions for its 45 demo tiles.

    python scripts/make_web_demo.py hasan_m2_full_cosine_batch32_20epochs --name "M2 tuned, full INT8"
    python scripts/make_web_demo.py final_v1 --name "Final model, full INT8"

Copies runs/<exp_id>/model_int8.tflite to deploy/web/model.tflite, copies one test tile per class (the first
of each class in data/splits/test_robustness_subset.csv) to deploy/web/tiles/, and writes deploy/web/tiles.json
with the class names and what the model predicts for each tile on this PC. The page then shows how many of its
own predictions on the phone or laptop are identical to the PC's (the plan's "accuracy must match the PC" check).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import tensorflow as tf

from src.data import DEFAULT_DATA_ROOT, load_class_names
from src.tflite_utils import TFLiteModel

WEB = REPO / "deploy" / "web"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp_id")
    ap.add_argument("--name", default=None, help="model name shown on the page")
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    a = ap.parse_args()

    src = REPO / "runs" / a.exp_id / "model_int8.tflite"
    if not src.exists():
        raise SystemExit(f"{src} not found: export it first (python -m src.export_tflite {a.exp_id} --variants int8)")
    names = load_class_names()
    with open(REPO / "data" / "splits" / "test_robustness_subset.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    first = {}
    for r in rows:
        first.setdefault(int(r["label"]), r["path"])

    (WEB / "tiles").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, WEB / "model.tflite")
    model = TFLiteModel(src, num_threads=1)
    tiles, correct = [], 0
    for label in range(len(names)):
        rel = first[label]
        shutil.copy2(Path(a.data_root) / rel, WEB / "tiles" / Path(rel).name)
        img = tf.io.decode_jpeg(tf.io.read_file(str(Path(a.data_root) / rel)), channels=3)
        x = tf.clip_by_value(tf.image.resize(tf.cast(img, tf.float32), (224, 224), antialias=True), 0, 255)
        probs = model.predict(np.round(x.numpy())[None].astype(np.float32))[0]
        pred = int(probs.argmax())
        correct += pred == label
        tiles.append({"file": f"tiles/{Path(rel).name}", "label": label, "pc_pred": pred,
                      "pc_conf": round(float(probs[pred]), 3)})
    size = src.stat().st_size / 1e6
    meta = {"classes": names, "tiles": tiles, "model": f"{a.name or a.exp_id} ({size:.1f} MB)", "pc_correct": correct,
            "exp_id": a.exp_id}
    (WEB / "tiles.json").write_text(json.dumps(meta, indent=0), encoding="utf-8")
    print(f"deploy/web now serves {a.exp_id} ({size:.2f} MB); PC gets {correct}/45 demo tiles right")


if __name__ == "__main__":
    main()
