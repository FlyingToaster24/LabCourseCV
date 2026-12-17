# Browser / phone deployment (Phase 4)

A static web page that runs our INT8 TFLite model on whatever device opens it, with the same runtime as the
course's browser-inference example (tfjs-tflite, WebAssembly). Phase 4 allows deployment in the browser or on
your own phone. Nothing is uploaded: the model runs on the device.

What it does: tap one of 45 test tiles (one per class) or upload any image, and it shows the top-5 classes with
confidence and the inference time. **Benchmark this device** runs the latency protocol from the plan (batch 1,
224 x 224, one thread, 50 warm-up + median of 200), classifies all 45 tiles, and checks that every prediction is
identical to the PC's. **Copy results** gives a text block for the poster or results.csv.

## Run it

```
python deploy/web/serve.py
```

Open the printed address on the laptop, or on a phone in the same Wi-Fi (allow Python through the firewall if
Windows asks). Any other static host works too, e.g. GitHub Pages on this folder. Opening `index.html` directly
from the file system does not work (browsers block loading the model from `file://`).

Tested 17 Dec in headless Chrome: model loads, 45/45 predictions identical to the PC (PC: 40/45 correct).

## Swap the model

```
python scripts/make_web_demo.py final_v1 --name "Final model, full INT8"
```

copies `runs/<exp_id>/model_int8.tflite` to `model.tflite` and records the PC's predictions in `tiles.json`.
`scripts/run_remaining.py` does this automatically for the final model.

Files: `index.html` (the page), `model.tflite`, `tiles.json` + `tiles/` (45 NWPU test tiles), `lib/` (TensorFlow.js
core + CPU backend 4.22.0 and tfjs-tflite 0.0.1-alpha.10 with its WebAssembly runtime, from npm).
