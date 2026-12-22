"""Create the image assets of the A0 poster in deliverables/poster/assets/.

    python scripts/poster_assets.py

Needs Pillow, numpy, segno and ai-edge-litert; no dataset and no GPU.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "deliverables" / "poster" / "assets"
TILES = REPO_ROOT / "deploy" / "web" / "tiles"
MODEL = REPO_ROOT / "runs" / "qat_final" / "model_int8.tflite"
REPO_URL = "https://github.com/FlyingToaster24/LabCourseCV"

# Pixel positions of the pictures inside the two source figures.
CORRUPTION_X = {
    "clean": (85, 627), "gaussian_noise": (672, 1215), "motion_blur": (1260, 1802),
    "defocus_blur": (1847, 2389), "jpeg": (2434, 2977), "low_light": (3022, 3564),
    "haze": (3609, 4152), "downsample": (4197, 4739),
}
CORRUPTION_Y = (682, 1225)  # severity-2 row

FAILURE_X = [(703, 1219), (1278, 1794), (1854, 2370), (2429, 2946)]
FAILURE_Y = [(200, 716), (840, 1356), (1479, 1995), (2118, 2635), (2758, 3274)]
FAILURES = {  # name: (row, column), counted from 1
    "palace_as_church": (1, 2), "railway_station_as_railway": (2, 2),
    "church_as_palace": (3, 4), "commercial_area_as_church": (4, 1),
}


def save_jpg(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, quality=92)


def crop(img: Image.Image, xs: tuple, ys: tuple, inset: int) -> Image.Image:
    return img.crop((xs[0] + inset, ys[0] + inset, xs[1] - inset, ys[1] - inset))


def class_of(tile: Path) -> str:
    return tile.stem.rsplit("_", 1)[0]  # <class>_<nnn>.jpg


def make_tiles(tiles: list[Path]) -> None:
    for tile in tiles:
        big = Image.open(tile).convert("RGB").resize((640, 640), Image.LANCZOS)
        save_jpg(big, OUT / "tiles" / f"{class_of(tile)}.jpg")


def make_predictions(tiles: list[Path]) -> None:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        raise SystemExit("Missing package: pip install ai-edge-litert")

    classes = (REPO_ROOT / "data" / "classes.txt").read_text().split()
    net = Interpreter(str(MODEL))
    net.allocate_tensors()
    inp, out = net.get_input_details()[0], net.get_output_details()[0]
    scale, zero_point = out["quantization"]

    rows, wrong = [], []
    for tile in tiles:
        # The model takes raw pixels 0..255; Rescaling is inside.
        img = Image.open(tile).convert("RGB").resize((224, 224), Image.BILINEAR)
        net.set_tensor(inp["index"], np.asarray(img).astype(inp["dtype"])[None])
        net.invoke()
        probs = (net.get_tensor(out["index"])[0].astype(float) - zero_point) * scale
        best = int(probs.argmax())
        rows.append([class_of(tile), tile.name, classes[best], f"{probs[best]:.4f}"])
        if classes[best] != class_of(tile):
            wrong.append(class_of(tile))

    with open(OUT / "tile_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["class", "file", "predicted", "confidence"])
        writer.writerows(rows)
    print(f"{len(rows) - len(wrong)}/{len(rows)} tiles correct, wrong: {', '.join(wrong)}")


def make_crops() -> None:
    figure = Image.open(REPO_ROOT / "figures" / "comparison" / "corruption_examples.png")
    for name, xs in CORRUPTION_X.items():
        save_jpg(crop(figure, xs, CORRUPTION_Y, 2), OUT / "corruptions" / f"{name}.jpg")

    figure = Image.open(REPO_ROOT / "figures" / "qat_final" / "failure_cases_int8_test.png")
    for name, (row, col) in FAILURES.items():
        img = crop(figure, FAILURE_X[col - 1], FAILURE_Y[row - 1], 3)
        save_jpg(img, OUT / "failures" / f"{name}.jpg")


def make_qr() -> None:
    try:
        import segno
    except ImportError:
        raise SystemExit("Missing package: pip install segno")
    qr = segno.make(REPO_URL, error="m", micro=False)
    scale = -(-900 // qr.symbol_size(border=1)[0])  # round up to at least 900 px
    qr.save(str(OUT / "qr_repo.png"), scale=scale, border=1, dark="#072140", light="white")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tiles = sorted(TILES.glob("*.jpg"))
    make_tiles(tiles)
    make_predictions(tiles)
    make_crops()
    make_qr()
    print(f"assets written to {OUT}")


if __name__ == "__main__":
    main()
