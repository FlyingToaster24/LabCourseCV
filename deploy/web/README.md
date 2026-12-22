# Browser / phone deployment (Phase 4)

A static web page that runs our INT8 TFLite model on whatever device opens it, with the same runtime as the
course's browser-inference example (tfjs-tflite, WebAssembly). Phase 4 allows deployment in the browser or on
your own phone. Nothing is uploaded: the model runs on the device.

What it does: tap one of 45 test tiles (one per class) or upload any image, and it shows the top-5 classes with
confidence and the inference time. **Benchmark this device** runs the latency protocol from the plan (batch 1,
224 x 224, one thread, 50 warm-up + median of 200), classifies all 45 tiles, and checks that every prediction is
identical to the PC's. **Copy results** gives a text block for the poster or results.csv.

`demo.html` is the presentation version for the poster session and the video: drag a test image into the middle (or
drop or choose any image file of your own) and the predicted class appears in large type. "Classify all 45 images" runs
the whole set and lists the mistakes. Open `http://localhost:8000/demo.html`. The demo video is a recording of this page,
see `deliverables/video/`.

## Run it

```
python deploy/web/serve.py
```

Open the printed address on the laptop, or on a phone in the same Wi-Fi (allow Python through the firewall if
Windows asks). Any other static host works too, e.g. GitHub Pages on this folder. Opening `index.html` directly
from the file system does not work (browsers block loading the model from `file://`).

The model is `qat_final` (final model, quantization-aware INT8, 93.90 % on the test set) since 22 Dec, before that
`final_v1` INT8 PTQ. Tested 22 Dec in headless Chrome: 45/45 predictions identical to the PC (PC: 40/45 correct).

## Swap the model

```
python scripts/make_web_demo.py qat_final --name "Final model, quantization-aware INT8"
```

copies `runs/<exp_id>/model_int8.tflite` to `model.tflite` and records the PC's predictions in `tiles.json`.
`scripts/run_remaining.py` does this too, but with the PTQ model (`final_v1`), so run the line above again afterwards.

Files: `index.html` (the page), `model.tflite`, `tiles.json` + `tiles/` (45 NWPU test tiles), `lib/` (TensorFlow.js
core + CPU backend 4.22.0 and tfjs-tflite 0.0.1-alpha.10 with its WebAssembly runtime, from npm).
