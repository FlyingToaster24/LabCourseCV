"""Method M3, last step: quantization-aware training (QAT) of a trained run, then full-INT8 TFLite.

    python -m src.qat configs/qat.yaml                                         # QAT of baseline_v1
    python -m src.qat configs/qat.yaml --set qat.base_run=final_v1 --set exp_id=qat_final
    python -m src.qat configs/qat.yaml --set qat.base_run=prune_final_s50 --set qat.preserve_sparsity=true \
        --set exp_id=qat_prune_final_s50                                       # pruned + INT8, zeros kept
    python -m src.qat configs/qat.yaml --quick                                 # pipeline check on a tiny subset

The plan: try QAT if post-training full INT8 loses more than about 1 percentage point. On the
baseline it loses 0.9 points (91.10 -> 90.22 % test), so QAT is a borderline case; this script
makes it a one-command experiment.

Starts from runs/<qat.base_run>/model.keras and uses that run's data and model settings. The
backbone is flattened (as in src.prune), every layer except the Rescaling input layer gets fake
quantization (TF-MOT default 8-bit scheme, BatchNorm folded into the convolutions), and the model
fine-tunes for qat.epochs at qat.lr. With qat.preserve_sparsity the pruning-preserving scheme is
used, so a pruned model stays pruned.

Writes runs/<exp_id>/ in the usual layout, but the deliverable is the TFLite file:
    config.yaml, history.csv, train_summary.json
    model_int8.tflite    full-integer, uint8 in/out, raw pixels 0..255 (same interface as export_tflite int8)
    model_qat.weights.h5 QAT weights; rebuild with make_qat_model(flatten_mobilenet_v2(...)) and load_weights
Then: python -m src.evaluate <exp_id> --split val --variant int8
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot
import tf_keras as keras
import yaml

from src.augment import build_augmenter
from src.config import load_config, save_config
from src.data import load_class_names, load_split, make_dataset
from src.export_tflite import representative_dataset
from src.models import load_model
from src.prune import KeepBestAfterRamp, flatten_mobilenet_v2
from src.train import HistoryLogger

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
QUICK = ["data.limit_train=256", "data.limit_val=128", "data.batch_size=32", "qat.epochs=1"]
NOT_QUANTIZED = (keras.layers.InputLayer, keras.layers.Rescaling)


class _PrunePreserveScheme(tfmot.experimental.combine.Default8BitPrunePreserveQuantizeScheme):
    """TF-MOT's sparsity-preserving scheme, except that it leaves the Rescaling input layer alone.

    Its registry answers supports() = True for Rescaling and then fails in get_quantize_config(); the default
    scheme answers False, so the input layer stays float in both schemes."""

    def get_quantize_registry(self):
        reg = super().get_quantize_registry()
        supports = reg.supports
        reg.supports = lambda layer: False if isinstance(layer, NOT_QUANTIZED) else supports(layer)
        return reg


def make_qat_model(flat: keras.Model, preserve_sparsity: bool) -> keras.Model:
    annotate = tfmot.quantization.keras.quantize_annotate_layer

    def wrap(layer):
        return layer if isinstance(layer, NOT_QUANTIZED) else annotate(layer)

    # The wrappers reuse the trained layer objects, so the weights carry over. (Do not set_weights from
    # `flat` here: the wrapped layers list their weights in a different order.)
    annotated = keras.models.clone_model(flat, clone_function=wrap)
    if preserve_sparsity:
        return tfmot.quantization.keras.quantize_apply(annotated, _PrunePreserveScheme())
    return tfmot.quantization.keras.quantize_apply(annotated)


def calibrate_ranges(qat: keras.Model, flat: keras.Model, img_size: int, n: int = 300) -> int:
    """Start QAT from calibrated activation ranges instead of TF-MOT's default [-6, 6].

    TF-MOT learns activation ranges with a moving average (decay 0.999), so from the default start a
    few epochs are not enough and MobileNetV2 activations beyond +-6 stay clipped (accuracy near chance
    at the start). Here every quant_<layer> output range is set to the min/max of <layer> in the float
    model over n training images (the same calibration TFLite PTQ uses), and the classifier's
    pre-activation range to the min/max of the logits. One forward pass in training mode first sets
    the weight ranges. Returns the number of ranges set.
    """
    images = np.concatenate([x[0].numpy() for x in representative_dataset(img_size, n)()])
    qat(images[:32], training=True)  # LastValue weight quantizers take the current weight min/max
    targets, names = [], []
    for w in qat.weights:
        head, _, leaf = w.name.rpartition("/")
        if leaf.startswith("output_min") and head.startswith("quant_"):
            names.append(head[len("quant_"):])
    probe = keras.Model(flat.input, [flat.get_layer(nm).output for nm in names] + [flat.get_layer("pool").output])
    lo = {nm: np.inf for nm in names}
    hi = {nm: -np.inf for nm in names}
    logit_lo, logit_hi = np.inf, -np.inf
    kernel, bias = flat.get_layer("classifier").get_weights()
    for i in range(0, len(images), 8):  # 8 at a time: all layer outputs of 50 images need ~5 GB
        outs = probe(images[i:i + 8], training=False)
        for nm, o in zip(names, outs[:-1]):
            lo[nm], hi[nm] = min(lo[nm], float(tf.reduce_min(o))), max(hi[nm], float(tf.reduce_max(o)))
        logits = outs[-1].numpy() @ kernel + bias
        logit_lo, logit_hi = min(logit_lo, logits.min()), max(logit_hi, logits.max())
    count = 0
    for w in qat.weights:
        head, _, leaf = w.name.rpartition("/")
        nm = head[len("quant_"):] if head.startswith("quant_") else None
        if nm in lo and leaf.startswith("output_min"):
            w.assign(min(lo[nm], 0.0)); count += 1
        elif nm in hi and leaf.startswith("output_max"):
            w.assign(max(hi[nm], 0.0)); count += 1
        elif nm == "classifier" and leaf.startswith("pre_activation_min"):
            w.assign(min(float(logit_lo), 0.0)); count += 1
        elif nm == "classifier" and leaf.startswith("pre_activation_max"):
            w.assign(max(float(logit_hi), 0.0)); count += 1
    return count


def convert_int8(model: keras.Model, img_size: int) -> bytes:
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative_dataset(img_size, 300)  # only for the float Rescaling input op
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.uint8
    return conv.convert()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="YAML config, e.g. configs/qat.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--quick", action="store_true", help="tiny run to check the pipeline (exp_id gets _quick)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, (QUICK if args.quick else []) + args.overrides)
    q = cfg["qat"]
    base_dir = RUNS_DIR / q["base_run"]
    if not (base_dir / "model.keras").exists():
        raise SystemExit(f"{base_dir / 'model.keras'} not found")
    if args.quick:
        cfg["exp_id"] += "_quick"
    base_cfg = yaml.safe_load((base_dir / "config.yaml").read_text(encoding="utf-8"))
    if (base_cfg.get("prune") or {}).get("policy") == "xnnpack" and base_cfg["prune"].get("sparsity", 0) > 0:
        raise SystemExit("QAT is set up for dense or standard-pruned runs, not the xnnpack padding variant")
    limits = {k: cfg["data"][k] for k in ("limit_train", "limit_val", "batch_size")}
    cfg["data"], cfg["model"], cfg["train"] = dict(base_cfg["data"]), base_cfg["model"], base_cfg["train"]
    cfg["data"].update({k: v for k, v in limits.items() if v and (args.quick or k != "batch_size")})
    if not args.quick:
        cfg["data"]["batch_size"] = q["batch_size"]
    d = cfg["data"]

    run_dir = RUNS_DIR / cfg["exp_id"]
    if run_dir.exists():
        if not (args.overwrite or args.quick):
            raise SystemExit(f"{run_dir} already exists. Pick a new exp_id or pass --overwrite.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    save_config(cfg, run_dir / "config.yaml")
    keras.utils.set_random_seed(cfg["seed"])
    print(f"Experiment {cfg['exp_id']}  |  QAT of {q['base_run']}, {q['epochs']} epochs, lr {q['lr']}"
          f"{', sparsity preserved' if q['preserve_sparsity'] else ''}")

    n_cls = len(load_class_names())
    one_hot = lambda x, y: (x, tf.one_hot(y, n_cls))
    train_ds = make_dataset("train", img_size=d["img_size"], batch_size=d["batch_size"],
                            augment=build_augmenter(d["augment"]), cache=d["cache"],
                            limit=d["limit_train"], seed=cfg["seed"]).map(one_hot).prefetch(tf.data.AUTOTUNE)
    val_ds = make_dataset("val", img_size=d["img_size"], batch_size=d["batch_size"], cache=d["cache"],
                          limit=d["limit_val"], seed=cfg["seed"]).map(one_hot)

    base = load_model(base_dir / "model.keras")
    flat = flatten_mobilenet_v2(base, cfg)
    qat = make_qat_model(flat, q["preserve_sparsity"])
    print(f"Calibrated {calibrate_ranges(qat, flat, d['img_size'])} quantization ranges on 300 training images")
    qat.compile(optimizer=keras.optimizers.Adam(q["lr"]),
                loss=keras.losses.CategoricalCrossentropy(label_smoothing=cfg["train"]["label_smoothing"]),
                metrics=[keras.metrics.CategoricalAccuracy(name="accuracy"),
                         keras.metrics.TopKCategoricalAccuracy(k=5, name="top5")])
    logger = HistoryLogger(run_dir / "history.csv")
    logger.phase = "Q"
    keep = KeepBestAfterRamp(first_epoch=1)
    t0 = time.perf_counter()
    qat.fit(train_ds, validation_data=val_ds, epochs=q["epochs"], verbose=2, callbacks=[logger, keep])
    minutes = (time.perf_counter() - t0) / 60
    if keep.weights is not None:
        qat.set_weights(keep.weights)

    qat.save_weights(run_dir / "model_qat.weights.h5")  # QAT weights incl. learned ranges (rebuild with make_qat_model)
    data = convert_int8(qat, d["img_size"])
    (run_dir / "model_int8.tflite").write_bytes(data)
    (run_dir / "export.json").write_text(json.dumps(
        {"int8": {"file": "model_int8.tflite", "size_mb": round(len(data) / 1e6, 3), "from": "QAT"}}, indent=2),
        encoding="utf-8")

    best = next((r for r in logger.rows if r["epoch"] == keep.best_epoch), logger.rows[-1])
    summary = {
        "exp_id": cfg["exp_id"], "owner": cfg["owner"], "method": cfg["method"],
        "config": " ".join([args.config] + (["--quick"] if args.quick else []) + [f"--set {o}" for o in args.overrides]),
        "base_run": q["base_run"], "preserve_sparsity": q["preserve_sparsity"],
        "best_epoch": best["epoch"], "best_val_loss": best["val_loss"], "best_val_accuracy": best["val_accuracy"],
        "best_val_top5": best["val_top5"], "epochs_run": len(logger.rows), "train_minutes": round(minutes, 1),
        "params": int(base.count_params()), "tflite_int8_mb": round(len(data) / 1e6, 3), "tensorflow": tf.__version__,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone in {minutes:.1f} min. Kept epoch {best['epoch']} (QAT val_accuracy {best['val_accuracy']:.4f}). "
          f"Wrote {run_dir / 'model_int8.tflite'} ({len(data) / 1e6:.2f} MB)")
    print(f"Next: python -m src.evaluate {cfg['exp_id']} --split val --variant int8")


if __name__ == "__main__":
    main()
