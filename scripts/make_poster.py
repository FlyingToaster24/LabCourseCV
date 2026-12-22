"""Builds the A0 group poster as an editable PowerPoint file and as a PDF.

    pip install python-pptx pillow
    python scripts/poster_assets.py      # once: image tiles, crops, QR code
    python scripts/make_poster.py        # -> deliverables/poster/poster_A0.pptx and .pdf

Every result on the poster is read from results/ and runs/*/history.csv, so after new rows
(for example latency_device_ms from the deployment hardware) just run the script again.
Texts and authors are in this file. All positions are millimetres on an A0 portrait page.
The PDF export needs LibreOffice ("soffice"); without it, export the PDF from PowerPoint.
"""

from __future__ import annotations

import csv
import filecmp
import re
import shutil
import subprocess
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Mm, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables" / "poster"
ASSETS = OUT / "assets"

# ------------------------------------------------------------------ settings

TITLE = ["Sorting aerial images on board", "with a 2.8 MB model"]
AUTHORS = "Yiğitalp, Hasan, Denis, Kevin"
COURSE = "Lab Course Mobile Computer Vision, winter 2026/27"
# Wording, TUM logo, professorship logo and QR code come from the course template (Poster_BGD_template.pptx).
DEPARTMENT = ["Department of Aerospace and Geodesy", "TUM School of Engineering and Design", "Technische Universität München"]
ADDRESS = ["**Technical University of Munich**", "Professorship for Big Geospatial Data Management",
           "Department of Aerospace and Geodesy", "Lise-Meitner-Straße 9, 85521 Ottobrunn, Germany"]

W, H = 841, 1189
MARGIN = 38
GAP = 19
COL = (W - 2 * MARGIN - 3 * GAP) / 4


def col_x(i: int) -> float:
    return MARGIN + i * (COL + GAP)


def span(n: int) -> float:
    return n * COL + (n - 1) * GAP


NAVY, BLUE, SKY = "072140", "3070B3", "98C6EA"  # TUM blues
GREY = "AEB9C3"  # the baseline in the robustness chart
ORANGE = "D9600F"  # only for the model we recommend
YELLOW = "FED702"  # only for wrong tiles in the header
INK, MUTED, RULE, TINT, WHITE = "1B2733", "55636F", "C9D2DA", "EEF3F7", "FFFFFF"

BODY, SMALL, HEAD = 26, 21, 41  # point sizes

# ------------------------------------------------------------------ results


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


RESULTS = read_csv(ROOT / "results" / "results.csv")
FINAL_LATENCY_MACHINE = "Alp-Desktop"  # all models timed there in one session


def result(exp_id: str, variant: str, column: str, split: str = "test", note: str = "") -> float | None:
    """Newest non-empty value for one model, as in the rest of the repo (the last row wins)."""
    value = None
    for r in RESULTS:
        if (r["exp_id"], r["variant"], r["split"]) == (exp_id, variant, split) and note in r["notes"] and r[column]:
            value = float(r[column])
    return value


def top1(exp_id, variant, split="test"):
    v = result(exp_id, variant, "top1", split)
    return None if v is None else 100 * v


def degraded(exp_id, variant):
    v = result(exp_id, variant, "acc_corruptions_mean", "robustness")
    return None if v is None else 100 * v


def ucmerced(exp_id, variant):
    v = result(exp_id, variant, "acc_ucmerced", "robustness")
    return None if v is None else 100 * v


def latency(exp_id, variant):
    return result(exp_id, variant, "latency_pc_ms", note=FINAL_LATENCY_MACHINE)


def per_corruption(name: str) -> dict[str, float]:
    groups: dict[str, list[float]] = {}
    for r in read_csv(ROOT / "results" / "robustness" / f"{name}.csv"):
        groups.setdefault(r["test"], []).append(100 * float(r["top1"]))
    return {k: sum(v) / len(v) for k, v in groups.items()}


BASE, M1, M2 = "baseline_v1", "m1_geo_photo_mixup", "hasan_m2_full_cosine_batch32_20epochs"
FINAL, PRUNED, QAT, QAT_PRUNED = "final_v1", "prune_final_s50", "qat_final", "qat_prune_final_s50"

# ------------------------------------------------------------------ drawing helpers

prs = Presentation()
prs.slide_width, prs.slide_height = Mm(W), Mm(H)
slide = prs.slides.add_slide(prs.slide_layouts[6])


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def group(name: str):
    """One PowerPoint group per figure, so it can be moved as a whole."""
    g = slide.shapes.add_group_shape()
    g.name = name
    return g.shapes


def flat(shape):
    """Removes the shadow that the default PowerPoint theme puts on every shape and line."""
    for ref in shape._element.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}effectRef"):
        ref.set("idx", "0")


def rect(x, y, w, h, fill, line=None, on=None, shape=MSO_SHAPE.RECTANGLE, line_pt=2.0):
    s = (slide.shapes if on is None else on).add_shape(shape, Mm(x), Mm(y), Mm(w), Mm(h))
    flat(s)
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(line_pt)
    else:
        s.line.fill.background()
    return s


def dot(cx, cy, d, fill, line=WHITE, on=None, line_pt=2.0):
    return rect(cx - d / 2, cy - d / 2, d, d, fill, line, on, MSO_SHAPE.OVAL, line_pt)


def rule(x1, y1, x2, y2, color=RULE, pt=1.5, on=None):
    c = (slide.shapes if on is None else on).add_connector(MSO_CONNECTOR.STRAIGHT, Mm(x1), Mm(y1), Mm(x2), Mm(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(pt)
    flat(c)


def curve(points, color, pt=5.0, on=None):
    fb = (slide.shapes if on is None else on).build_freeform(Mm(points[0][0]), Mm(points[0][1]), scale=1.0)
    fb.add_line_segments([(Mm(x), Mm(y)) for x, y in points[1:]], close=False)
    s = fb.convert_to_shape()
    flat(s)
    s.fill.background()
    s.line.color.rgb = rgb(color)
    s.line.width = Pt(pt)


def text(x, y, w, h, content, size=BODY, color=INK, bold=False, align="l", anchor="t", on=None, spacing=1.08, after=0):
    """content: string or list of paragraphs; **double asterisks** switch to bold."""
    tb = (slide.shapes if on is None else on).add_textbox(Mm(x), Mm(y), Mm(w), Mm(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    for i, par in enumerate([content] if isinstance(content, str) else content):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        p.line_spacing = spacing
        p.space_after = Pt(after)
        for j, piece in enumerate(re.split(r"\*\*", par)):
            if piece:
                r = p.add_run()
                r.text = re.sub(r"(?<=\d) (?=%|MB|ms|points|percentage|million)", "\u00a0", piece)  # keep number and unit together
                r.font.size = Pt(size)
                r.font.bold = bold or j % 2 == 1
                r.font.color.rgb = rgb(color)
    return tb


def picture(path: Path, x, y, w, h, alt: str, on=None):
    """Places an image cropped (centred) to the box."""
    with Image.open(path) as im:
        ratio = im.width / im.height
    pic = (slide.shapes if on is None else on).add_picture(str(path), Mm(x), Mm(y), Mm(w), Mm(h))
    if ratio > w / h:
        pic.crop_left = pic.crop_right = (1 - (w / h) / ratio) / 2
    else:
        pic.crop_top = pic.crop_bottom = (1 - ratio / (w / h)) / 2
    pic._element.nvPicPr.cNvPr.set("descr", alt)


SHORT = {"thermal_power_station": "power station", "rectangular_farmland": "rect. farmland"}  # to fit under the tiles


def nice(name: str) -> str:
    return name.replace("_", " ")


# ------------------------------------------------------------------ header with one tile per class


def tum_logo(x, y, w, color):
    """The TUM logo as a vector shape, outline as in the course template (73 x 38 units)."""
    outline = [(28, 0), (28, 31), (36, 31), (36, 0), (73, 0), (73, 38), (66, 38), (66, 7), (58, 7), (58, 38), (51, 38), (51, 7),
               (43, 7), (43, 38), (21, 38), (21, 7), (14, 7), (14, 38), (7, 38), (7, 7), (0, 7), (0, 0)]
    k = w / 73
    fb = slide.shapes.build_freeform(Mm(x + outline[0][0] * k), Mm(y + outline[0][1] * k), scale=1.0)
    fb.add_line_segments([(Mm(x + a * k), Mm(y + b * k)) for a, b in outline[1:]], close=True)
    s = fb.convert_to_shape()
    s.name = "TUM logo"
    flat(s)
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(color)
    s.line.fill.background()


def header() -> float:
    bottom = 368
    rect(0, 0, W, bottom, NAVY)
    text(MARGIN, 21, 400, 38, DEPARTMENT, size=28, color=SKY, spacing=1.0)
    tum_logo(W - MARGIN - 70, 22, 70, WHITE)
    text(MARGIN, 67, 765, 96, TITLE, size=116, color=WHITE, bold=True, spacing=0.92)
    text(MARGIN, 160, span(2), 14, f"45 kinds of scene, {top1(QAT, 'int8'):.1f} % correct on unseen images, {latency(QAT, 'int8'):.1f} ms per image",
         size=29, color=SKY)
    text(col_x(2) + 24, 160, span(2) - 24, 14, AUTHORS, size=29, color=WHITE, bold=True, align="r")
    text(col_x(2), 174, span(2), 10, COURSE, size=21, color=SKY, align="r")

    tiles = read_csv(ASSETS / "tile_predictions.csv")
    right = sum(t["class"] == t["predicted"] for t in tiles)
    text(MARGIN, 178, 520, 11, f"One test tile per class. The final model gets {right} of these 45 right. "
         "Yellow frames are its mistakes, with its answer below.", size=21, color=WHITE)

    gutter, th = 2.2, 42
    pitch = (W - 2 * MARGIN + gutter) / 15
    tw = pitch - gutter
    g = group("Tiles, one per class")
    for i, t in enumerate(tiles):
        x, y = MARGIN + (i % 15) * pitch, 190 + (i // 15) * 58.5
        picture(ASSETS / "tiles" / f"{t['class']}.jpg", x, y, tw, th, f"Aerial tile: {nice(t['class'])}", on=g)
        ok = t["class"] == t["predicted"]
        label = SHORT.get(t["class"], nice(t["class"]))
        text(x, y + th + 1.2, tw + 4, 7, label, size=16, color=WHITE, on=g, spacing=0.95)
        if not ok:
            rect(x, y, tw, th, None, YELLOW, on=g, line_pt=5)
            text(x, y + th + 7.2, tw + 1.5, 7, nice(t["predicted"]) + "?", size=16, color=YELLOW, bold=True, on=g)
    return bottom


# ------------------------------------------------------------------ task, model, targets


def heading(x, y, w, title, size=HEAD):
    text(x, y, w, 30, title, size=size, color=NAVY, bold=True, spacing=0.98)


def intro(y):
    heading(col_x(0), y, COL, "The task")
    text(col_x(0), y + 19, COL, 90, [
        "A small satellite or drone takes more pictures than it can send down. If it recognises what each image "
        "tile shows, it can send airports and ships first and hold back cloud.",
        "We train a network on the public NWPU-RESISC45 set, 31,500 aerial tiles in 45 classes, and shrink it "
        "for small hardware."], after=8)

    heading(col_x(1), y, span(1), "The network")
    g = group("MobileNetV2 diagram")
    stages = [("224", 24, 0), ("112", 18, 4), ("56", 14, 6), ("28", 10.5, 8), ("14", 7.5, 13), ("7", 5, 26)]
    x, base = col_x(1), y + 34
    picture(ASSETS / "tiles" / "harbor.jpg", x, base - 13, 26, 26, "Input tile: harbour", on=g)
    text(x, base + 14.5, 26, 8, "224 px", size=16, color=MUTED, align="c", on=g)
    cx = x + 33
    for label, height, width in stages[1:]:
        rect(cx, base - height * 0.72, width, height * 1.44, BLUE, on=g)
        text(cx - 6, base + 14.5, width + 12, 8, label, size=16, color=MUTED, align="c", on=g)
        cx += width + 6.5
    rule(cx - 3, base, cx + 5, base, MUTED, 3, on=g)
    text(cx + 8, base - 13, 45, 26, ["**harbor**", "1 of 45", "classes"], size=20, anchor="m", on=g)
    text(col_x(1), y + 60, COL, 50, "**MobileNetV2**, pretrained on ImageNet, 2.3 million weights. We train the new output layer "
         "first, then everything. 18,900 tiles train it, 6,300 guide our choices, 6,300 are kept for the final test.")

    x, w = col_x(2), span(2)
    heading(x, y, w, "What it had to reach, and what it does")
    device = result(QAT, "int8", "latency_device_ms")
    time_row = (("Time per tile on the device", "real time", f"{device:.1f} ms") if device else
                ("Time per tile (desktop CPU, one thread)", "real time", f"{latency(QAT, 'int8'):.1f} ms"))
    rows = [("Correct on 6,300 unseen tiles", "90 % or more", f"{top1(QAT, 'int8'):.1f} %"),
            ("File size", "5 MB or less", f"{result(QAT, 'int8', 'size_mb'):.1f} MB"),
            time_row,
            ("Correct on degraded tiles (blur, noise, haze …)", "small loss", f"{degraded(QAT, 'int8'):.1f} %")]
    if ucmerced(QAT, "int8"):
        rows.append(("Correct on another dataset (UC Merced)", "small loss", f"{ucmerced(QAT, 'int8'):.1f} %"))
    step, number = (20.5, 46) if len(rows) == 4 else (17, 40)
    text(x + 208, y + 19, 70, 10, "Target", size=SMALL, color=MUTED)
    text(x + w - 95, y + 19, 95, 10, "Our final model", size=SMALL, color=MUTED, align="r")
    for i, (what, target, got) in enumerate(rows):
        yy = y + 29 + i * step
        rule(x, yy, x + w, yy)
        text(x, yy, 205, step, what, size=27, anchor="m")
        text(x + 208, yy, 70, step, target, size=27, color=MUTED, anchor="m")
        text(x + w - 110, yy - 1.5, 110, step, got, size=number, color=ORANGE, bold=True, align="r", anchor="m")


# ------------------------------------------------------------------ the four methods

CH = 76  # chart height


def axis(g, x, y, w, h, lo, hi, ticks, label=""):
    """Horizontal grid with labels; returns the value -> y function."""
    def fy(v):
        return y + h - (v - lo) / (hi - lo) * h
    for t in ticks:
        rule(x, fy(t), x + w, fy(t), on=g)
        text(x - 15, fy(t) - 5, 12.5, 10, f"{t:g}", size=20, color=MUTED, align="r", anchor="m", on=g)
    if label:
        text(x - 15, y - 13, w + 15, 9, label, size=20, color=MUTED, on=g)
    return fy


def method(i, y, title, owner, chart, paragraphs):
    x = col_x(i)
    heading(x, y, COL + 4, title, size=36)
    text(x, y + 31, COL, 10, owner, size=SMALL, color=MUTED)
    chart(x, y + 57)
    text(x, y + 57 + CH + 23, COL, 80, paragraphs, after=7)


def chart_m1(x, y):
    g = group("Chart: augmentation")
    x0, w = x + 15, COL - 15
    fy = axis(g, x0, y, w, CH, 70, 95, [70, 75, 80, 85, 90, 95], "% correct on 2,250 test tiles, 32-bit")
    runs = [(BASE, "fp32"), ("m1_geometric", "keras"), ("m1_geo_photo", "keras"), (M1, "keras")]
    xs = [x0 + 14 + k * (w - 34) / 3 for k in range(4)]
    for values, color, name, dy in (([top1(e, v, "robustness") for e, v in runs], BLUE, "clean tiles", 6),
                                    ([degraded(e, v) for e, v in runs], NAVY, "degraded tiles", 6)):
        pts = [(a, fy(b)) for a, b in zip(xs, values)]
        curve(pts, color, on=g)
        for k, (a, b) in enumerate(pts):
            dot(a, b, 6, color, on=g)
            if k in (0, 3):
                text(a - 14, b - 14, 28, 9, f"{values[k]:.1f}", size=21, bold=True, align="c", on=g)
        text(xs[1] - 10, pts[1][1] + dy, 80, 9, name, size=20, color=color, bold=True, on=g)
    for a, lab in zip(xs, (["none"], ["flip, turn,", "zoom"], ["+ colour"], ["+ MixUp"])):
        text(a - 22, y + CH + 3, 44, 16, lab, size=20, color=MUTED, align="c", on=g, spacing=0.95)


def chart_m2(x, y):
    g = group("Chart: learning-rate schedule")
    x0, w = x + 15, COL - 15
    fy = axis(g, x0, y, w, CH, 76, 96, [80, 85, 90, 95], "% correct on validation tiles, per epoch")

    def fx(e):
        return x0 + 4 + (e - 1) / 19 * (w - 8)

    for exp, color, name, lx, ly in ((BASE, NAVY, ["baseline"], 15.4, 89.2), (M2, BLUE, ["tuned"], 8.2, 95.3)):
        h = [100 * float(r["val_accuracy"]) for r in read_csv(ROOT / "runs" / exp / "history.csv")]
        curve([(fx(k + 1), fy(v)) for k, v in enumerate(h)], color, on=g)
        dot(fx(len(h)), fy(h[-1]), 6, color, on=g)
        text(fx(lx), fy(ly), 62, 18, name, size=20, color=color, bold=True, on=g, spacing=0.95)
    rule(fx(5.5), y, fx(5.5), y + CH, MUTED, 1.5, on=g)
    text(fx(5.5) + 9, y + CH - 11, 90, 9, "whole network trains", size=20, color=MUTED, on=g)
    for e in (1, 5, 10, 15, 20):
        text(fx(e) - 10, y + CH + 3, 20, 9, str(e), size=20, color=MUTED, align="c", on=g)


def chart_m3(x, y):
    g = group("Chart: quantization")
    text(x, y - 13, 110, 9, "File size in MB, final model", size=20, color=MUTED, on=g)
    text(x + COL - 66, y - 13, 34, 9, "correct", size=20, color=MUTED, align="r", on=g)
    text(x + COL - 30, y - 13, 30, 9, "time", size=20, color=MUTED, align="r", on=g)
    rows = [("32-bit float", FINAL, "fp32", NAVY), ("16-bit float", FINAL, "fp16", NAVY),
            ("INT8 weights only", FINAL, "dynamic", BLUE), ("INT8", FINAL, "int8", BLUE),
            ("INT8, trained for it", QAT, "int8", ORANGE)]
    step = (CH + 12) / 5
    for k, (name, exp, variant, color) in enumerate(rows):
        yy = y + k * step
        size = result(exp, variant, "size_mb")
        text(x, yy - 2, 100, 8, name, size=20, bold=color == ORANGE, on=g)
        rect(x, yy + 8.6, size / 9.101 * 84, 6.4, color, on=g)
        text(x + size / 9.101 * 84 + 2.5, yy + 6.8, 20, 10, f"{size:.1f}", size=21, bold=True, anchor="m", on=g)
        text(x + COL - 66, yy + 6.8, 34, 10, f"{top1(exp, variant):.1f} %", size=21, bold=True, align="r", anchor="m", on=g)
        text(x + COL - 32, yy + 6.8, 32, 10, f"{latency(exp, variant):.1f} ms", size=20, align="r", anchor="m", on=g)


def chart_m4(x, y):
    g = group("Chart: pruning")
    x0, w = x + 15, COL - 15
    fy = axis(g, x0, y, w, CH, 70, 95, [70, 75, 80, 85, 90, 95], "% correct on validation tiles, baseline in INT8")
    runs = [(0, BASE), (30, "prune_std_s30"), (50, "prune_std_s50"), (70, "prune_std_s70"), (80, "prune_std_s80")]

    def fx(s):
        return x0 + 26 + s / 80 * (w - 38)

    pts = [(fx(s), fy(top1(e, "int8", "val"))) for s, e in runs]
    curve(pts, BLUE, on=g)
    for (s, e), (a, b) in zip(runs, pts):
        dot(a, b, 6, BLUE, on=g)
        v = top1(e, "int8", "val")
        if s == 80:
            text(a - 32, b - 5, 28, 10, f"{v:.1f}", size=21, bold=True, align="r", anchor="m", on=g)
        else:
            text(a - 14 if s < 70 else a - 24, b + 4.5, 28, 9, f"{v:.1f}", size=21, bold=True, align="c", on=g)
        text(a - 12, y + CH + 3, 24, 9, f"{s}", size=20, color=MUTED, align="c", on=g)
        text(a - 12, y + CH + 11, 24, 9, f"{result(e, 'int8', 'size_gzip_mb', 'val'):.1f}", size=20, color=INK, bold=True,
             align="c", on=g)
    text(x, y + CH + 3, 34, 9, "% cut", size=20, color=MUTED, on=g)
    text(x, y + CH + 11, 34, 9, "zip MB", size=20, color=MUTED, on=g)


def methods(y):
    base32, tuned32 = top1(BASE, "fp32"), top1(M2, "fp32")
    ptq, qat, fp = top1(FINAL, "int8"), top1(QAT, "int8"), top1(FINAL, "fp32")
    faster = latency(FINAL, "fp32") / latency(QAT, "int8")
    smaller = 100 * (1 - result(PRUNED, "int8", "size_gzip_mb") / result(FINAL, "int8", "size_gzip_mb"))
    stopped = top1("hasan_m2_full_cosine_batch32", "keras", "val")
    if stopped is None:  # this run is only in the M2 table, not in results.csv
        stopped = next(100 * float(r["top1"]) for r in read_csv(ROOT / "results" / "m2" / "full_batch32_20_epochs.csv")
                       if r["exp_id"] == "hasan_m2_full_cosine_batch32")
    method(0, y, "Varied training images make it sturdier", "Data augmentation, Denis", chart_m1, [
        "Aerial tiles have no fixed “up”, so we flip, turn and zoom them, shift their colours and blend pairs (MixUp).",
        f"Degraded tiles (blurred, noisy, hazy, see below) gain most: **{degraded(BASE, 'fp32'):.1f} to {degraded(M1, 'keras'):.1f} %**."])
    method(1, y, f"Better training settings add {tuned32 - base32:.1f} points", "Hyperparameter tuning, Hasan", chart_m2, [
        f"Test accuracy rises from {base32:.1f} to **{tuned32:.1f} %** with a learning rate that fades out along a cosine curve, "
        "smaller batches and longer training.",
        f"Cut off after 13 epochs, it reached only {stopped:.1f} % on validation tiles."])
    method(2, y, f"INT8 is a third of the size and {faster:.1f} times as fast", "Quantization, Yiğitalp", chart_m3, [
        f"INT8 uses 8 bits per number instead of 32. Used throughout, it costs **{fp - ptq:.1f} percentage points**.",
        f"Three more epochs that imitate the rounding (quantization-aware training) win back {qat - ptq:.1f}."])
    method(3, y, "Half the weights can go, but speed stays the same", "Pruning, Kevin", chart_m4, [
        f"Without half its weights the zipped file is **{smaller:.0f} % smaller**. Beyond 70 %, accuracy collapses. The rise at 30 % "
        "comes from 8 extra training epochs.",
        "The processor still multiplies by the zeros, so it is no faster."])


# ------------------------------------------------------------------ robustness and mistakes


def robustness(y):
    x, w = col_x(0), span(3)
    a, b = per_corruption(f"{BASE}_int8"), per_corruption(f"{QAT}_int8")
    heading(x, y, w, "Haze costs little now, noise and motion blur still hurt")
    text(x, y + 18, w, 10, "We damaged 2,250 test tiles in seven ways. % correct, average of three strengths (medium shown), "
         "both models in INT8.", size=SMALL, color=MUTED)
    names = [("clean", "undamaged"), ("haze", "haze"), ("downsample", "coarser pixels"), ("low_light", "low light"),
             ("jpeg", "JPEG"), ("defocus_blur", "out of focus"), ("gaussian_noise", "sensor noise"), ("motion_blur", "motion blur")]
    g = group("Chart: robustness")
    pitch = (w + 7) / 8
    tw, full, ih = pitch - 7, 50, 50
    top = y + 34
    base = top + ih + 12 + full
    for i, (key, label) in enumerate(names):
        xx = x + i * pitch
        picture(ASSETS / "corruptions" / f"{'clean' if key == 'clean' else key}.jpg", xx, top, tw, ih, f"Harbour tile, {label}", on=g)
        text(xx, top + ih + 2, tw + 5, 9, label, size=SMALL, bold=True, on=g)
        bw = (tw - 2) / 2
        for k, (v, color) in enumerate(((a[key], GREY), (b[key], ORANGE))):
            h = v / 100 * full
            rect(xx + k * (bw + 2), base - h, bw, h, color, on=g)
            text(xx + k * (bw + 2) - 2, base - h + 1.5, bw + 4, 9, f"{v:.0f}", size=22, bold=True,
                 color=NAVY if k == 0 else WHITE, align="c", on=g)
    yy = base + 5
    rect(x, yy + 1.2, 7, 7, GREY, on=g)
    text(x + 10, yy, 60, 10, "baseline", size=SMALL, on=g)
    rect(x + 52, yy + 1.2, 7, 7, ORANGE, on=g)
    text(x + 62, yy, 80, 10, "our final model", size=SMALL, on=g)
    text(x + 142, yy, w - 142, 10, f"Average over all damage: {degraded(BASE, 'int8'):.1f} % before, **{degraded(QAT, 'int8'):.1f} %** now. Sensor noise did not improve.",
         size=SMALL + 2, align="r", on=g)


def mistakes(y):
    x = col_x(3)
    heading(x, y, COL + 5, "It confuses lookalikes", size=36)
    text(x, y + 18, COL, 10, "True class, then the model’s answer", size=SMALL, color=MUTED)
    pairs = {(r["true_class"], r["predicted_class"]): r["count"]
             for r in read_csv(ROOT / "figures" / QAT / "failure_pairs_int8_test.csv")}
    tw = (COL - 9) / 2
    g = group("Typical mistakes")
    for i, (t, p) in enumerate((("palace", "church"), ("railway_station", "railway"), ("church", "palace"), ("commercial_area", "church"))):
        xx, yy = x + (i % 2) * (tw + 9), y + 34 + (i // 2) * 63
        picture(ASSETS / "failures" / f"{t}_as_{p}.jpg", xx, yy, tw, 43, f"{nice(t)} tile classified as {nice(p)}", on=g)
        text(xx, yy + 44.5, tw + 4, 16, [nice(t), f"**{p}?** {pairs[(t, p)]} of 140 times"], size=20, on=g, spacing=1.0)
    text(x, y + 160, COL, 10, "Its four most common mistakes.", size=20, color=MUTED)


# ------------------------------------------------------------------ comparison and recommendation


def comparison(y):
    x, w = col_x(0), span(3)
    heading(x, y, w, "All models compared")
    rows = [("Baseline", BASE, "qat_baseline_v1"), ("Augmentation", M1, None), ("Tuning", M2, None),
            ("Augmentation + tuning", FINAL, QAT), ("The same, half pruned", PRUNED, QAT_PRUNED)]
    g = group("Chart: all models")
    lx = x + 122
    for k, (color, name, width) in enumerate(((NAVY, "32-bit float", 52), (SKY, "INT8", 32), (ORANGE, "INT8, trained for it", 70))):
        dot(lx + 205 + sum((52, 32, 70)[:k]) + 4, y + 9, 7.5, color, on=g)
        text(lx + 215 + sum((52, 32, 70)[:k]), y + 4, width, 10, name, size=SMALL, anchor="m", on=g)
    p1, p2, pw1, pw2 = lx, lx + 205, 172, 168
    top, step = y + 38, 22
    bottom = top + step * len(rows)
    rect(x - 5, top + 3 * step, w + 10, step, TINT, on=g)

    def panel(px, pw, lo, hi, ticks, label):
        def fx(v):
            return px + (v - lo) / (hi - lo) * pw
        text(px, top - 14, pw, 10, label, size=SMALL, color=MUTED, on=g)
        for t in ticks:
            rule(fx(t), top, fx(t), bottom, on=g)
            text(fx(t) - 12, bottom + 1.5, 24, 9, f"{t:g} %", size=18, color=MUTED, align="c", on=g)
        return fx

    f1 = panel(p1, pw1, 90, 95, [90, 91, 92, 93, 94, 95], "Correct on 6,300 test tiles")
    f2 = panel(p2, pw2, 70, 82, [70, 73, 76, 79, 82], "Correct on degraded tiles")
    text(x + w - 45, top - 14, 45, 10, "Zipped INT8", size=SMALL, color=MUTED, align="r", on=g)
    for k, (name, exp, qat) in enumerate(rows):
        cy = top + (k + 0.5) * step
        text(x, cy - 9, 122, 18, [f"**{name}**", "our choice, trained for INT8"] if exp == FINAL else name, size=23, anchor="m",
             on=g, spacing=0.95)
        float_variant = "keras" if exp == M1 else "fp32"  # the M1 run was not exported to TFLite
        for fx, metric in ((f1, top1), (f2, degraded)):
            marks = [(metric(exp, float_variant), NAVY), (metric(exp, "int8"), SKY),
                     (metric(qat, "int8") if qat else None, ORANGE)]
            marks = [(v, c) for v, c in marks if v is not None]
            if len(marks) > 1:
                rule(fx(min(v for v, _ in marks)), cy, fx(max(v for v, _ in marks)), cy, MUTED, 3, on=g)
            for v, c in marks:
                dot(fx(v), cy, 8.5, c, on=g)
                if (exp, c) in ((BASE, SKY), (FINAL, ORANGE)):  # start and end of the project
                    text(fx(v) - 14, cy + (4.2 if exp == BASE else -11.5), 28, 8, f"{v:.1f}", size=19, bold=True, align="c", on=g)
        size = result(qat or exp, "int8", "size_gzip_mb")
        text(x + w - 45, cy - 7, 45, 14, f"{size:.1f} MB" if size else "no INT8", size=24 if size else 20,
             color=INK if size else MUTED, align="r", anchor="m", on=g)
    text(x, bottom + 13, w, 20, "Scales do not start at 0. Missing dots were not measured. Every INT8 file is 2.8 MB unzipped and takes 3.5 ms per tile "
         "(desktop CPU, one thread, median of one shared session).", size=20, color=MUTED)
    for exp in (BASE, M2, FINAL, PRUNED):  # the sentence above must stay true
        assert round(result(exp, "int8", "size_mb"), 1) == 2.8 and round(latency(exp, "int8"), 1) == 3.5, exp


def recommendation(y):
    x = col_x(3)
    heading(x, y, COL + 4, "We choose the model trained for INT8", size=36)
    rerun = [100 * float(r["top1"]) for r in RESULTS if r["exp_id"] == "m1_geometric" and r["split"] == "val"]
    open_tests = [name for name, done in (("speed on the target device", result(QAT, "int8", "latency_device_ms")),
                                          ("images from another dataset", ucmerced(QAT, "int8"))) if not done]
    open_text = f" Still to be tested: {' and '.join(open_tests)}." if open_tests else ""
    abroad = (f" On UC Merced, a US dataset it never saw, it gets **{ucmerced(QAT, 'int8'):.1f} %**; the baseline gets "
              f"{ucmerced(BASE, 'int8'):.1f} %.") if ucmerced(QAT, "int8") else ""
    demo_is_final = filecmp.cmp(ROOT / "deploy/web/model.tflite", ROOT / "runs" / QAT / "model_int8.tflite", shallow=False)
    demo = "This model" if demo_is_final else "The INT8 model before this training"
    text(x, y + 32, COL, 140, [
        f"It gets **{top1(QAT, 'int8'):.1f} %** right in 2.8 MB and does best on degraded tiles of all full INT8 models. "
        f"Pruning only shrinks the download and scores {degraded(QAT, 'int8') - degraded(QAT_PRUNED, 'int8'):.1f} points lower there.{abroad}",
        f"**Keep in mind.** Small gaps may be chance: the one run we repeated moved by {max(rerun) - min(rerun):.1f} points."
        f"{open_text}",
        f"**Demo.** {demo} also runs in a web browser. No image leaves the device."], after=7)


def footer(y):
    rule(MARGIN, y, W - MARGIN, y)
    top, size = y + 5.5, 30
    picture(ASSETS / "template" / "professorship_logo.png", MARGIN, top, size, size, "Logo of the Professorship for Big Geospatial Data Management")
    text(MARGIN + size + 7, top, 172, size, ADDRESS, size=19, color=INK, anchor="m", spacing=1.0)
    text(col_x(1) + 34, top, 292, size, [
        "Data: Cheng, Han, Lu, “Remote Sensing Image Scene Classification: Benchmark and State of the Art”, Proc. IEEE, 2017. "
        "Network: Sandler et al., “MobileNetV2: Inverted Residuals and Linear Bottlenecks”, CVPR 2018. "
        "Built with TensorFlow, TF Model Optimization Toolkit and TensorFlow Lite."], size=17, color=MUTED, anchor="m", spacing=1.0)
    right = W - MARGIN
    picture(ASSETS / "template" / "professorship_qr.png", right - size, top, size, size, "QR code of the professorship, from the course template")
    text(right - size - 46, top, 42, size, "**The chair**", size=17, align="r", anchor="m")
    picture(ASSETS / "qr_repo.png", right - size - 82, top, size, size, "QR code to the GitHub repository")
    text(right - size - 130, top, 44, size, ["**Our code**", "**and results**"], size=17, align="r", anchor="m")


# ------------------------------------------------------------------ build


def set_theme_font(font: str) -> None:
    """Texts carry no font of their own, so changing the theme font restyles the whole poster."""
    for rel in prs.slide_masters[0].part.rels.values():
        if rel.reltype.endswith("/theme"):
            part = rel.target_part
            part._blob = re.sub(rb'(<a:(?:major|minor)Font>\s*<a:latin typeface=")[^"]*', rb"\g<1>" + font.encode(), part.blob)


def main() -> None:
    set_theme_font("Arial")
    header()
    intro(382)
    methods(512)
    robustness(760)
    mistakes(760)
    comparison(943)
    recommendation(943)
    footer(1138)
    prs.core_properties.title = " ".join(TITLE)
    prs.core_properties.author = AUTHORS
    OUT.mkdir(parents=True, exist_ok=True)
    pptx = OUT / "poster_A0.pptx"
    prs.save(pptx)
    print("wrote", pptx)
    soffice = shutil.which("soffice")
    if not soffice:
        print("LibreOffice not found: export the PDF from PowerPoint")
        return
    subprocess.run([soffice, "--headless", "--convert-to",
                    'pdf:impress_pdf_Export:{"Quality":{"type":"long","value":"95"},"ReduceImageResolution":{"type":"boolean","value":"false"}}',
                    "--outdir", str(OUT), str(pptx)], check=True)


if __name__ == "__main__":
    main()
