# Running the remaining training on a GPU desktop

**Done on 18 Dec 2026** (results in `results/results.csv`). Keep this page for a re-run.

The whole training chain is one resumable command: `python scripts/run_remaining.py`. It runs the M1 sweep,
the combined final model, pruning, QAT, evaluation, robustness, latency and all figures, and skips whatever is
already done. Expected time on one modern NVIDIA GPU (RTX 2080 Ti / 3060 class): **about 3–4 hours**.
A pipeline check of the whole chain (`--smoke`) passed on 17 Dec.

## 1. TensorFlow with the GPU

TensorFlow has **no GPU support on native Windows** (it would silently train on the CPU, about 10x slower).
On a Windows desktop, use WSL2 (Ubuntu); on a Linux desktop, skip to step 2.

1. In PowerShell as administrator: `wsl --install -d Ubuntu-24.04`, restart, open "Ubuntu" and create a user.
2. Install or update the normal **Windows** NVIDIA driver (Game Ready or Studio). Do *not* install a Linux driver
   inside WSL. Check in Ubuntu: `nvidia-smi` must list your GPU.
3. In Ubuntu: `sudo apt update && sudo apt install -y python3-venv git unzip`

## 2. Code, environment, dataset

```bash
git clone https://github.com/FlyingToaster24/LabCourseCV.git
cd LabCourseCV
python3 -m venv .venv && source .venv/bin/activate
pip install "tensorflow[and-cuda]==2.21.*" "tf-keras==2.21.*" "tensorflow-model-optimization==0.8.1" \
            pyyaml matplotlib opencv-python-headless ai-edge-litert
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"   # must not be []
```

Dataset: copy the `NWPU-RESISC45` folder (45 class folders, 31,500 JPEGs, ~420 MB) from the laptop, e.g. as a zip
on a USB stick, and unzip it **inside the Linux file system** (`~/data/`, not `/mnt/c/...`, which is slow):

```bash
unzip NWPU-RESISC45.zip -d ~/data/
export NWPU_ROOT=~/data/NWPU-RESISC45
```

RAM: 8 GB is enough (the pipeline caches the JPEG bytes, about 0.5 GB). GPU memory: 6 GB or more.

## 3. Run

```bash
python scripts/run_remaining.py --dry-run      # shows what is done and what will run
python scripts/run_remaining.py                # the whole chain; safe to re-run after any interruption
```

- Every step is a separate process and every finished run is kept, so after a crash, a reboot or a closed lid you
  just start the same command again.
- Progress: `logs/run_remaining.log` (and the console). Each training step prints one line per epoch.
- Keep the PC from going to sleep (Windows: Settings > System > Power > Sleep: Never, while it runs).
- Only the latency stage uses the CPU on purpose: all models are timed there in one session, so the numbers are
  comparable with each other (they replace the cloud-VM numbers from 16 Dec in every figure).
- Optional: with the UC Merced dataset unzipped somewhere, add `--ucmerced ~/data/UCMerced_LandUse/Images` for the
  real domain-shift test.

| Stage | What | Time on a GPU (rough) |
| --- | --- | --- |
| m1 | m1_geometric, m1_geo_photo, m1_geo_photo_mixup (baseline recipe + augmentation) | 3 x 15–25 min |
| final | final_v1 = M2 recipe + best M1 variant, 20 epochs, then FP32/FP16/dynamic/INT8 export and test | 30–40 min |
| prune | prune_final_s50 (50 % standard pruning), 8 epochs, export, test | 15–20 min |
| qat | qat_baseline_v1, qat_final, qat_prune_final_s50, 3 epochs each | 3 x 8–10 min |
| robustness | 7 corruptions x 3 severities for ~9 models | 15–25 min |
| latency | every TFLite file, 7 interleaved rounds, CPU 1 thread | 15–20 min |
| figures | comparison table + figures, curves, failure cases, `deliverables/` refreshed | 2 min |

Automatic decisions (printed and logged): the best M1 variant is the one with the highest validation accuracy, and
the final model is `final_v1` only if it beats the M2 model on validation; otherwise pruning and QAT use the M2 model.

## 4. Afterwards

```bash
git pull
git add results figures deliverables docs
git add -f runs/final_v1/model_int8.tflite runs/prune_final_s50/model_int8.tflite runs/qat_final/model_int8.tflite
git commit -m "Final pipeline: M1 sweep, final model, pruning, QAT, robustness, latency"
git push
```

Then the poster numbers and figures can be updated from `deliverables/` and `figures/comparison/`.

## Alternative: the group's JupyterLab server

The chair's Phase 4 server for our group (link in Moodle, "Group 5") has an RTX 2080 Ti with TensorFlow 2.21.
The same command works there from a JupyterLab terminal, after cloning the repo and uploading the dataset zip.
