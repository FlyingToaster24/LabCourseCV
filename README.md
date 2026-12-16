# LabCourseCV: NWPU-RESISC45 scene classification on edge hardware

TUM Lab Course Mobile Computer Vision (W26/27). Group: Alper, Hasan, Denis, Kevin.
Plan, owners and deadlines: `Mobile CV Lab Project Plan (NWPU-RESISC45).md` (export of the shared plan doc).

## Setup

With uv (recommended):

```
uv sync
```

With plain pip:

```
python -m venv .venv
.venv\Scripts\activate          # Linux: source .venv/bin/activate
pip install -r requirements.txt
```

GPU: TensorFlow has no GPU support on native Windows. On a Linux machine with an NVIDIA GPU (PC pool) install
`pip install "tensorflow[and-cuda]==2.21.*"` instead of plain `tensorflow`.

## Dataset

The images are not in git. Every machine needs a copy of NWPU-RESISC45 (the folder with the 45 class folders),
and the environment variable `NWPU_ROOT` points to it:

```
$env:NWPU_ROOT = "D:\data\NWPU-RESISC45"      # Windows PowerShell
export NWPU_ROOT=/path/to/NWPU-RESISC45        # Linux
```

Without `NWPU_ROOT`, the folder `NWPU-RESISC45/` in the repo root is used (ignored by git).

The train/val/test split is fixed for the whole project and lives in git:
`data/classes.txt` and `data/splits/{train,val,test}.csv` (18,900 / 6,300 / 6,300 images, stratified,
seed 42, see `data/splits/split_info.json`). Do not regenerate them.

## Workflow: one experiment

Every experiment is one YAML file in `configs/` (only the keys that differ from the defaults in
`src/config.py`), or an existing config plus `--set` overrides.

```
python scripts/run_pipeline.py configs/baseline.yaml                         # while tuning: validation only
python scripts/run_pipeline.py configs/baseline.yaml --test --variants fp32 int8   # finished configuration
python scripts/run_pipeline.py configs/baseline.yaml --set exp_id=hp_lr3e-4 --set train.lr=3e-4
```

The pipeline runs these steps, which also work on their own:

| Step | Command | Output |
| --- | --- | --- |
| Train | `python -m src.train configs/baseline.yaml` | `runs/<exp_id>/model.keras`, `history.csv`, `train_summary.json` |
| Evaluate | `python -m src.evaluate <exp_id> --split val` | metrics, confusion matrix, predictions in `runs/<exp_id>/eval/` + a row in `results/results.csv` |
| Export | `python -m src.export_tflite <exp_id> --variants fp32 fp16 dynamic int8` | `runs/<exp_id>/model_<variant>.tflite` |
| Evaluate TFLite | `python -m src.evaluate <exp_id> --split test --variant int8` | as above, plus latency |
| Latency only | `python -m src.benchmark_latency <exp_id> --variant int8` | `runs/<exp_id>/latency_int8.json` |
| Figures | `python -m src.plots <exp_id>` | `figures/<exp_id>/` (PNG, 300 dpi, for the poster) |

Quick pipeline check (a few minutes, also without GPU): `python -m src.train configs/baseline.yaml --quick`.

`runs/` stays on your machine (copy finished runs to the NAS to share models). `results/results.csv`
and `figures/` are in git: pull before you run, commit and push right after, so rows from different
people do not conflict.

## Pruning (M4)

Starts from a trained run (default `baseline_v1`, copy `runs/baseline_v1/` from the NAS first) and
fine-tunes it while TF-MOT zeroes out the smallest weights. Settings: `configs/prune.yaml`.

```
python scripts/prune_sweep.py --check                      # ~15-minute check on a tiny subset, nothing logged
python scripts/prune_sweep.py --baseline                   # standard policy, 30/50/70/80 %, val rows + figure
python scripts/prune_sweep.py --policy xnnpack             # only 1x1 convs, sparse TFLite for XNNPACK
python -m src.prune configs/prune.yaml --set prune.sparsity=0.7 --set exp_id=prune_std_s70   # one run
```

Split between Colab and the PC pool (latency only counts from the PC pool):

1. Colab, accuracy: `notebooks/prune_sweep_colab.ipynb` (runs both policies with `--no-latency`, backs every run up
   to Google Drive, resumes after a disconnect).
2. PC pool, latency: copy the `runs/prune_*` folders from Drive into `runs/`, then
   `python scripts/prune_sweep.py --latency-only` and `python scripts/prune_sweep.py --latency-only --policy xnnpack`.
   This re-evaluates the existing TFLite files with latency and redraws `figures/pruning/`.

Models saved on Windows (e.g. `runs/baseline_v1/model.keras`) store their weight keys with backslashes and do
not open with plain `keras.models.load_model` on Linux or macOS. Load them with `src.models.load_model`, which
all scripts use.

Each run is a normal run folder (`runs/prune_std_s70/`), so `src.evaluate`, `src.export_tflite` and
`src.plots` work on it as usual. `python -m src.plot_pruning` draws accuracy, gzipped size and latency
against sparsity from `results/results.csv` into `figures/pruning/`.

## Quantization-aware training, robustness, comparison (added 16 Dec)

```
python -m src.qat configs/qat.yaml                         # M3: QAT of baseline_v1 -> runs/qat_baseline_v1/model_int8.tflite
python -m src.qat configs/qat.yaml --set qat.base_run=prune_final_s50 --set qat.preserve_sparsity=true --set exp_id=qat_prune_final_s50
python -m src.robustness baseline_v1:int8 hasan_m2_full_cosine_batch32_20epochs:int8   # 7 corruptions x 3 severities
python -m src.robustness final_v1:int8 --ucmerced D:\data\UCMerced_LandUse\Images     # + real domain shift (19 classes)
python scripts/latency_batch.py --machine "<name>"           # all TFLite files, one machine, one session
python -m src.plot_compare --machine "<name>"                # comparison table + poster figures in figures/comparison/
python -m src.failure_cases <exp_id> --variant int8 --name "Final model"   # misclassified test tiles
```

- `src/qat.py` starts from calibrated activation ranges (300 training images), not TF-MOT's default [-6, 6];
  without that the QAT model starts near chance and a few epochs do not recover it.
- `src/robustness.py` uses a fixed 2,250-tile test subset (50 per class, `data/splits/test_robustness_subset.csv`),
  so every model sees identical corrupted images. Results: `results/robustness/<exp_id>_<variant>.csv` plus one
  `split=robustness` row per model in `results.csv`.
- Remaining GPU work (M1 sweep, combined final model, pruning it, QAT) is one notebook:
  `notebooks/final_pipeline_colab.ipynb`. New configs: `configs/m1_*.yaml`, `configs/m2_best.yaml`,
  `configs/final_v1.yaml`, `configs/qat.yaml`.

## Conventions

- Use `import tf_keras as keras`, not `tf.keras`. TF-MOT pruning and quantization-aware training only work with
  Keras 2 (`tf_keras`) models, and Keras 3 `.keras` files cannot be loaded by `tf_keras`.
- The data pipeline returns raw pixels in [0, 255]. Every model starts with
  `keras.layers.Rescaling(1 / 127.5, offset=-1)` (same as `mobilenet_v2.preprocess_input`), so exported
  TFLite models take raw pixels; the int8 model takes uint8 pixels directly.
- Training uses one-hot labels (needed for label smoothing and MixUp/CutMix); evaluation uses integer labels.
- Tune on `val`; evaluate on `test` only for finished configurations.
- Latency protocol: TFLite, batch 1, 224 x 224, 1 CPU thread, 50 warm-up + 200 timed runs, median.
  Compare only numbers from the same machine type.
- Never commit datasets, model weights, TFLite files or virtual environments (see `.gitignore`).

## Layout

```
configs/        one YAML per experiment (baseline.yaml = the frozen reference)
data/           classes.txt, splits/*.csv (fixed, in git)
docs/poster/    poster text drafts, one file per section
figures/        poster figures per experiment (in git)
results/        results.csv, one row per (experiment, variant, split)
scripts/        make_splits.py, smoke_test.py, run_pipeline.py, prune_sweep.py
src/            config, data, augment, models, train, evaluate, export_tflite, benchmark_latency, plots,
                prune, plot_pruning
```
