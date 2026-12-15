"""Model builders. All models take raw pixels in [0, 255]."""

from __future__ import annotations

import os
import re
import tempfile
import zipfile
from pathlib import Path

import tf_keras as keras


def build_model(cfg: dict, num_classes: int) -> tuple[keras.Model, keras.Model]:
    """Return (model, backbone). The backbone is returned so train.py can freeze/unfreeze it."""
    m, size = cfg["model"], cfg["data"]["img_size"]
    weights = None if str(m["weights"]).lower() == "none" else m["weights"]
    shape = (size, size, 3)

    inputs = keras.Input(shape, name="image")
    if m["arch"] == "mobilenet_v2":
        x = keras.layers.Rescaling(1 / 127.5, offset=-1, name="rescale")(inputs)  # = mobilenet_v2.preprocess_input
        backbone = keras.applications.MobileNetV2(input_shape=shape, alpha=m["alpha"], include_top=False, weights=weights)
    elif m["arch"] in ("mobilenet_v3_small", "mobilenet_v3_large"):
        cls = keras.applications.MobileNetV3Small if m["arch"].endswith("small") else keras.applications.MobileNetV3Large
        x = inputs  # MobileNetV3 has its own rescaling layer inside (include_preprocessing=True)
        backbone = cls(input_shape=shape, alpha=m["alpha"], include_top=False, weights=weights, include_preprocessing=True)
    else:
        raise ValueError(f"Unknown model.arch {m['arch']!r}")

    x = backbone(x, training=False)  # BatchNorm stays in inference mode, also when the backbone is unfrozen
    x = keras.layers.GlobalAveragePooling2D(name="pool")(x)
    x = keras.layers.Dropout(m["dropout"], name="dropout")(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="classifier")(x)
    model = keras.Model(inputs, outputs, name=f"{m['arch']}_{m['alpha']}")
    return model, backbone


def set_backbone_trainable(backbone: keras.Model, unfreeze) -> None:
    """unfreeze: False (freeze all), "all", or an int N (train only the last N layers)."""
    if unfreeze is False:
        backbone.trainable = False
        return
    backbone.trainable = True
    if unfreeze != "all":
        n = int(unfreeze)
        for layer in backbone.layers[:-n] if n > 0 else backbone.layers:
            layer.trainable = False


def load_model(path, compile: bool = False) -> keras.Model:
    """keras.models.load_model that also opens .keras files saved on another operating system.

    tf_keras names the groups in model.weights.h5 with the OS path separator, so a model saved
    on Windows has keys like 'layers\\dense/vars/0' and fails to load on Linux/macOS
    ("Layer 'Conv1' expected 1 variables, but received 0"), and the other way round. If the
    normal load fails, the weight keys are rewritten for this OS in a temporary copy; the
    weights themselves are not changed.
    """
    path = Path(path)
    try:
        return keras.models.load_model(path, compile=compile)
    except ValueError as err:
        if "variables" not in str(err):
            raise
    import h5py

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(path) as z:
            z.extractall(tmp)
        src, dst = Path(tmp, "model.weights.h5"), Path(tmp, "fixed.h5")
        with h5py.File(src, "r") as fi, h5py.File(dst, "w") as fo:
            for k, v in fi.attrs.items():
                fo.attrs[k] = v
            def copy(name, obj):  # every layer has a 'vars' group, also when it holds no weights
                head, sep, tail = name.rpartition("vars")
                if not sep or (head and not head.endswith("/")) or (tail and not tail.startswith("/")):
                    return
                inner = [p for p in re.split(r"[\\/]", head) if p]
                target = os.sep.join(inner) + "/vars" + tail if inner else "vars" + tail
                if isinstance(obj, h5py.Dataset):
                    fo.create_dataset(target, data=obj[()])
                else:
                    fo.require_group(target)

            fi.visititems(copy)
        dst.replace(src)
        fixed = Path(tmp, "model.keras")
        with zipfile.ZipFile(fixed, "w", zipfile.ZIP_STORED) as z:
            for f in ("metadata.json", "config.json", "model.weights.h5"):
                z.write(Path(tmp, f), f)
        print(f"Note: {path} was saved on another OS; loaded it with the weight keys rewritten for this one.")
        return keras.models.load_model(fixed, compile=compile)
