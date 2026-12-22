"""Prepare the on-device benchmark page (deploy/web/benchmark/): copy the models, record the PC's predictions.

    python scripts/make_benchmark_page.py

Copies the TFLite files listed in MODELS from runs/ to deploy/web/benchmark/models/ and writes reference.json with
what each model predicts on this PC for the 45 demo tiles in deploy/web/tiles/. The page compares its own predictions
with these, which is the plan's "accuracy on the device must match the PC" check. Needs no dataset: the tiles are in
git. Afterwards: python deploy/web/serve.py and open <address>/benchmark/ on the device.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data import load_class_names  # noqa: E402
from src.tflite_utils import TFLiteModel  # noqa: E402

WEB = REPO / "deploy" / "web"
OUT = WEB / "benchmark"
# (exp_id, variant, name on the page, what it is for)
MODELS = [
    ("baseline_v1", "fp32", "Baseline FP32", "reference, not compressed"),
    ("baseline_v1", "int8", "Baseline INT8", "post-training quantization"),
    ("final_v1", "int8", "Final INT8", "post-training quantization"),
    ("prune_final_s50", "int8", "Final pruned INT8", "50 % zeros, post-training quantization"),
    ("qat_final", "int8", "Final INT8 QAT", "recommended model"),
]


def main() -> None:
    names = load_class_names()
    tiles = []
    for label, name in enumerate(names):
        found = sorted(p for p in (WEB / "tiles").glob(f"{name}_*.jpg") if p.stem.rpartition("_")[0] == name)
        if len(found) != 1:
            raise SystemExit(f"expected one tile for {name} in {WEB / 'tiles'}, found {len(found)}")
        tiles.append({"file": f"tiles/{found[0].name}", "label": label})
    images = []
    for t in tiles:
        img = tf.io.decode_jpeg(tf.io.read_file(str(WEB / t["file"])), channels=3)
        images.append(tf.clip_by_value(tf.image.resize(tf.cast(img, tf.float32), (224, 224), antialias=True), 0, 255).numpy())

    (OUT / "models").mkdir(parents=True, exist_ok=True)
    models = []
    for exp_id, variant, name, role in MODELS:
        src = REPO / "runs" / exp_id / f"model_{variant}.tflite"
        shutil.copyfile(src, OUT / "models" / f"{exp_id}_{variant}.tflite")
        model = TFLiteModel(src, num_threads=1)
        pred = [int(model.predict(np.round(x)[None].astype(np.float32))[0].argmax()) for x in images]
        correct = sum(p == t["label"] for p, t in zip(pred, tiles))
        models.append({"exp_id": exp_id, "variant": variant, "name": name, "role": role,
                       "file": f"{exp_id}_{variant}.tflite", "size_mb": round(src.stat().st_size / 1e6, 3),
                       "dtype": "float32" if variant == "fp32" else "int32", "pc_pred": pred, "pc_correct": correct})
        print(f"{name:>20}: {correct}/{len(tiles)} demo tiles correct on this PC")
    (OUT / "reference.json").write_text(json.dumps({"tiles": tiles, "models": models}), encoding="utf-8")
    print(f"Wrote {OUT / 'reference.json'}")


if __name__ == "__main__":
    main()
