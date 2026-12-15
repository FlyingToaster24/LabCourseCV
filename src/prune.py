"""Method M4: magnitude pruning of a trained run (TF-MOT), then fine-tuning.

    python -m src.prune configs/prune.yaml                                   # 50 % sparsity, all layers
    python -m src.prune configs/prune.yaml --set prune.sparsity=0.8 --set exp_id=prune_std_s80
    python -m src.prune configs/prune.yaml --set prune.policy=xnnpack --set exp_id=prune_xnn_s70 --set prune.sparsity=0.7
    python -m src.prune configs/prune.yaml --quick                           # pipeline check on a tiny subset

Starts from runs/<prune.base_run>/model.keras (baseline_v1 by default) and uses that run's
data and model settings, so the only difference to the base model is the pruning.

Policies:
    standard  every Conv2D and Dense kernel is pruned to the target sparsity (TF-MOT leaves the
              depthwise kernels alone; they hold under 2 % of the weights). Exported dense, so
              only the gzipped file gets smaller; latency stays as in the baseline.
    xnnpack   only the 1x1 convolutions are pruned (PruneForLatencyOnXNNPack). TFLite stores
              them in sparse format and XNNPACK can skip the zeros, so latency can drop too.
              The stock Python interpreter densifies them again at run time (no speed-up there);
              time these with XNNPACK sparse inference on, e.g. TFLite's benchmark_model tool.
              XNNPACK's sparse path only takes symmetric padding, so this variant uses
              ZeroPadding2D(1) + 'valid' for the first conv and the four stride-2 depthwise blocks
              (Keras pads those (0, 1) or with 'same'). Same output shapes, the features shift by
              one pixel; the fine-tuning absorbs that.

Sparsity ramps from 0 to the target with a polynomial schedule over the first prune.ramp share
of the steps, then the network fine-tunes at the final sparsity. The best epoch after the ramp
(lowest val_loss) is kept.

Writes runs/<exp_id>/ in the same layout as src.train, so src.evaluate, src.export_tflite
(sparse TFLite) and src.plots work unchanged:
    config.yaml, history.csv, model.keras (pruning wrappers stripped), train_summary.json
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

from src.augment import build_augmenter, build_mixer
from src.config import load_config, save_config
from src.data import load_class_names, load_split, make_dataset
from src.models import load_model
from src.train import HistoryLogger

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
QUICK = ["data.limit_train=256", "data.limit_val=128", "data.batch_size=32", "prune.epochs=2", "prune.frequency=2"]
PRUNABLE = (keras.layers.Conv2D, keras.layers.Dense)  # DepthwiseConv2D is a Conv2D subclass, see wrap()


def flatten_mobilenet_v2(model: keras.Model, cfg: dict, symmetric_padding: bool = False) -> keras.Model:
    """Same network as models.build_model, but with the backbone layers inline instead of a nested
    Model (TF-MOT cannot prune inside a nested model). Weights are copied by layer name."""
    m, size = cfg["model"], cfg["data"]["img_size"]
    if m["arch"] != "mobilenet_v2":
        raise SystemExit(f"Pruning is only set up for mobilenet_v2, the base run uses {m['arch']}")

    inputs = keras.Input((size, size, 3), name="image")
    x = keras.layers.Rescaling(1 / 127.5, offset=-1, name="rescale")(inputs)
    backbone = keras.applications.MobileNetV2(input_tensor=x, alpha=m["alpha"], include_top=False, weights=None)
    x = keras.layers.GlobalAveragePooling2D(name="pool")(backbone.output)
    x = keras.layers.Dropout(m["dropout"], name="dropout")(x)
    outputs = keras.layers.Dense(model.output_shape[-1], activation="softmax", name="classifier")(x)
    flat = keras.Model(inputs, outputs, name=model.name)
    if symmetric_padding:
        flat = _symmetric_padding(flat)

    source = {}
    for layer in model.layers:
        source[layer.name] = layer
        if isinstance(layer, keras.Model):
            source.update({sub.name: sub for sub in layer.layers})
    for layer in flat.layers:
        if layer.weights:
            layer.set_weights(source[layer.name].get_weights())
        # The baseline calls the backbone with training=False, so BatchNorm never updates.
        # A frozen BatchNorm layer in Keras 2 also runs in inference mode, which keeps that behaviour.
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    return flat


def _symmetric_padding(model: keras.Model) -> keras.Model:
    """Padding as PruneForLatencyOnXNNPack expects: Conv1 'same' -> ZeroPadding2D(1) + 'valid',
    and block_{1,3,6,13}_pad ((0, 1), (0, 1)) -> ((1, 1), (1, 1))."""
    config = model.get_config()
    for layer in config["layers"]:
        if layer["class_name"] == "ZeroPadding2D":
            layer["config"]["padding"] = ((1, 1), (1, 1))
    conv = next(l for l in config["layers"] if l["name"] == "Conv1")
    conv["config"]["padding"] = "valid"
    pad = {
        "class_name": "ZeroPadding2D",
        "config": {"name": "Conv1_pad", "trainable": True, "dtype": "float32",
                   "padding": ((1, 1), (1, 1)), "data_format": "channels_last"},
        "name": "Conv1_pad",
        "inbound_nodes": conv["inbound_nodes"],
    }
    conv["inbound_nodes"] = [[["Conv1_pad", 0, 0, {}]]]
    config["layers"].insert(config["layers"].index(conv), pad)
    return keras.Model.from_config(config)


def apply_pruning(model: keras.Model, p: dict, steps_per_epoch: int) -> keras.Model:
    total = p["epochs"] * steps_per_epoch
    # TF-MOT only updates the masks every `frequency` steps, so end on such a step or the
    # last update falls short of the target.
    end = max(1, round(p["ramp"] * total / p["frequency"])) * p["frequency"]
    schedule = tfmot.sparsity.keras.PolynomialDecay(
        initial_sparsity=0.0, final_sparsity=p["sparsity"], begin_step=0, end_step=end, frequency=p["frequency"])

    if p["policy"] == "xnnpack":
        return tfmot.sparsity.keras.prune_low_magnitude(
            model, pruning_schedule=schedule, pruning_policy=tfmot.sparsity.keras.PruneForLatencyOnXNNPack())
    if p["policy"] != "standard":
        raise ValueError(f"Unknown prune.policy {p['policy']!r} (standard | xnnpack)")

    # prune_low_magnitude(model) refuses layers it has no rule for (Rescaling), so wrap layer by layer.
    def wrap(layer):
        if isinstance(layer, PRUNABLE) and not isinstance(layer, keras.layers.DepthwiseConv2D):
            return tfmot.sparsity.keras.prune_low_magnitude(layer, pruning_schedule=schedule)
        return layer  # reuse as is, so the trained weights stay

    return keras.models.clone_model(model, clone_function=wrap)


def sparsity_report(model: keras.Model, pruned_layers: list[str]) -> dict:
    """Zeros in the kernels that were pruned, and non-zero weights in the whole model."""
    kernels = [model.get_layer(name).get_weights()[0] for name in pruned_layers]
    total = sum(w.size for w in kernels)
    zeros = sum(int((w == 0).sum()) for w in kernels)
    return {
        "pruned_layers": len(pruned_layers),
        "pruned_weights_share": round(total / model.count_params(), 4),
        "kernel_sparsity": round(zeros / max(total, 1), 4),
        "nonzero_params": int(sum(int(np.count_nonzero(w)) for w in model.get_weights())),
    }


class KeepBestAfterRamp(keras.callbacks.Callback):
    """Keeps the weights with the lowest val_loss, but only once the target sparsity is reached
    (an early epoch with fewer zeros would otherwise win)."""

    def __init__(self, first_epoch: int):
        super().__init__()
        self.first_epoch, self.best, self.best_epoch, self.weights = first_epoch, math.inf, None, None

    def on_epoch_end(self, epoch, logs=None):
        val_loss = (logs or {}).get("val_loss", math.inf)
        if epoch + 1 >= self.first_epoch and val_loss < self.best:
            self.best, self.best_epoch, self.weights = val_loss, epoch + 1, self.model.get_weights()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="YAML config, e.g. configs/prune.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--quick", action="store_true", help="tiny run to check the pipeline (exp_id gets _quick)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing run folder")
    args = ap.parse_args()

    cfg = load_config(args.config, (QUICK if args.quick else []) + args.overrides)
    p = cfg["prune"]
    if not 0 < p["sparsity"] < 1:
        raise SystemExit(f"prune.sparsity must be between 0 and 1, got {p['sparsity']}")
    base_dir = RUNS_DIR / p["base_run"]
    if not (base_dir / "model.keras").exists():
        raise SystemExit(f"{base_dir / 'model.keras'} not found. Copy the base run from the NAS into runs/ first.")
    if args.quick:
        cfg["exp_id"] += "_quick"

    # Data and model settings come from the base run; only the subset limits can be changed here.
    base_cfg = yaml.safe_load((base_dir / "config.yaml").read_text(encoding="utf-8"))
    limits = {k: cfg["data"][k] for k in ("limit_train", "limit_val", "batch_size")}
    cfg["data"], cfg["model"], cfg["train"] = dict(base_cfg["data"]), base_cfg["model"], base_cfg["train"]
    if args.quick:
        cfg["data"].update(limits)
    else:
        cfg["data"].update({k: v for k, v in limits.items() if k != "batch_size" and v})
    d = cfg["data"]

    run_dir = RUNS_DIR / cfg["exp_id"]
    if run_dir.exists():
        if not (args.overwrite or args.quick):
            raise SystemExit(f"{run_dir} already exists. Pick a new exp_id or pass --overwrite.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    save_config(cfg, run_dir / "config.yaml")

    keras.utils.set_random_seed(cfg["seed"])
    print(f"Experiment {cfg['exp_id']}  |  {p['policy']} pruning to {p['sparsity']:.0%} from {p['base_run']}  |  "
          f"GPU: {len(tf.config.list_physical_devices('GPU')) or 'none (CPU only, slow)'}")

    n_cls = len(load_class_names())
    one_hot = lambda x, y: (x, tf.one_hot(y, n_cls))
    train_ds = make_dataset("train", img_size=d["img_size"], batch_size=d["batch_size"],
                            augment=build_augmenter(d["augment"]), cache=d["cache"],
                            limit=d["limit_train"], seed=cfg["seed"]).map(one_hot)
    mixer = build_mixer(d["mix"], d["mix_alpha"])
    if mixer is not None:
        train_ds = train_ds.map(mixer, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = make_dataset("val", img_size=d["img_size"], batch_size=d["batch_size"], cache=d["cache"],
                          limit=d["limit_val"], seed=cfg["seed"]).map(one_hot)
    n_train = d["limit_train"] or len(load_split("train")[0])
    steps_per_epoch = math.ceil(n_train / d["batch_size"])

    base = load_model(base_dir / "model.keras")
    flat = flatten_mobilenet_v2(base, cfg, symmetric_padding=p["policy"] == "xnnpack")
    pruned = apply_pruning(flat, p, steps_per_epoch)
    pruned_layers = [l.layer.name for l in pruned.layers if type(l).__name__ == "PruneLowMagnitude"]  # wrapper class is not public
    print(f"{len(pruned_layers)} layers are pruned")

    loss = keras.losses.CategoricalCrossentropy(label_smoothing=cfg["train"]["label_smoothing"])
    pruned.compile(optimizer=keras.optimizers.Adam(p["lr"]), loss=loss,
                   metrics=[keras.metrics.CategoricalAccuracy(name="accuracy"),
                            keras.metrics.TopKCategoricalAccuracy(k=5, name="top5")])
    logger = HistoryLogger(run_dir / "history.csv")
    logger.phase = "P"
    ramp_epochs = math.ceil(p["ramp"] * p["epochs"])
    keep = KeepBestAfterRamp(first_epoch=max(1, ramp_epochs))

    t0 = time.perf_counter()
    pruned.fit(train_ds, validation_data=val_ds, epochs=p["epochs"], verbose=2,
               callbacks=[tfmot.sparsity.keras.UpdatePruningStep(), logger, keep])
    minutes = (time.perf_counter() - t0) / 60
    if keep.weights is not None:
        pruned.set_weights(keep.weights)

    final = tfmot.sparsity.keras.strip_pruning(pruned)
    export = keras.models.clone_model(final)
    export.set_weights(final.get_weights())
    export.save(run_dir / "model.keras")

    report = sparsity_report(export, pruned_layers)
    best = next((r for r in logger.rows if r["epoch"] == keep.best_epoch), logger.rows[-1])
    summary = {
        "exp_id": cfg["exp_id"],
        "owner": cfg["owner"],
        "method": cfg["method"],
        "config": " ".join([args.config] + (["--quick"] if args.quick else []) + [f"--set {o}" for o in args.overrides]),
        "base_run": p["base_run"],
        "policy": p["policy"],
        "target_sparsity": p["sparsity"],
        **report,
        "best_epoch": best["epoch"],
        "best_val_loss": best["val_loss"],
        "best_val_accuracy": best["val_accuracy"],
        "best_val_top5": best["val_top5"],
        "epochs_run": len(logger.rows),
        "train_minutes": round(minutes, 1),
        "params": int(export.count_params()),
        "tensorflow": tf.__version__,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone in {minutes:.1f} min. Pruned kernels {report['kernel_sparsity']:.1%} zero, "
          f"{report['nonzero_params']:,} of {export.count_params():,} weights non-zero. "
          f"Kept epoch {best['epoch']}: val_accuracy {best['val_accuracy']:.4f}")
    print(f"Saved {run_dir / 'model.keras'}")
    print(f"Next: python -m src.evaluate {cfg['exp_id']} --split val")


if __name__ == "__main__":
    main()
