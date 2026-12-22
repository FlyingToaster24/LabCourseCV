# CLAUDE.md: context for AI assistants working on this repo

TUM Lab Course Mobile Computer Vision (W26/27). Team: Yiğitalp, Hasan, Denis, Kevin.
(`Alp-Desktop` in the results is the name of Yiğitalp's computer. Do not rename it; the scripts look for it.)
Task: NWPU-RESISC45 scene classification (45 classes) with MobileNetV2, compressed for edge hardware,
presented as an A0 poster + a short video.

Read these first, in this order:
1. `docs/HANDOVER.md`: what is done, what is open, deadlines, how to run everything (state as of 22 Dec 2026).
2. `Mobile CV Lab Project Plan (NWPU-RESISC45).md`: the team plan (methods M1 to M4, owners, task list).
3. `README.md`: setup and the command for each pipeline step.

## Ground rules

- `results/results.csv` is the single source of truth. Every number on the poster and in the video comes from it.
  Rows are only appended (newest row per exp_id/variant/split wins). Pull before you run, commit right after.
- Fixed split in `data/splits/*.csv` (seed 42, 18,900 / 6,300 / 6,300). Never regenerate it. Tune on val; test only
  for finished configurations.
- Every model takes raw pixels 0..255 (a `Rescaling` layer sits inside the model).
- Keras 2 via `tf_keras` (not Keras 3), TensorFlow 2.21, TF-MOT 0.8.1.
- Load models with `src.models.load_model`, not `keras.models.load_model`. Files saved on Windows (like
  `runs/baseline_v1/model.keras`) have backslash weight keys and only load on Linux/macOS through that helper.
- Weights are gitignored (`runs/`, `*.keras`, `*.tflite`). Exceptions force-added on purpose:
  `runs/baseline_v1/`, `runs/prune_std_s50/` (best M4 setting on the baseline), Hasan's M2 runs, and the INT8 files
  of `final_v1`, `prune_final_s50` and `qat_final` (recommended model). The other files of those last three runs are
  only on Yiğitalp's desktop. Add others with `git add -f` only when a teammate needs the file.

## Compute

- All planned training is done (18 Dec, `scripts/run_remaining.py` on Yiğitalp's GPU desktop).
- GPU training without a GPU desktop: Google Colab. `notebooks/prune_sweep_colab.ipynb` is the template. It clones the repo, rebuilds the
  dataset from the Hugging Face copy `timm/resisc45` with the original file names (checked against the split CSVs;
  baseline accuracy reproduces exactly), backs every run up to Google Drive and resumes after a disconnect.
  A Colab Pro account allows one GPU session at a time. Colab cell output from `subprocess.run` is not shown in
  the notebook, so check the Drive backup for progress.
- Latency: what matters is that every model is timed on the
  same machine in one session: `python scripts/latency_batch.py --machine "<name>"` (1 thread, batch 1,
  50 warm-up, median of 200; needs only numpy + ai-edge-litert or tensorflow). The comparison table uses
  Yiğitalp's desktop CPU (18 Dec); a new model means re-timing every model there in one go.
- On-device latency goes into `latency_device_ms`: open `deploy/web/benchmark/` on the phone, then
  `python scripts/log_device_result.py result.json`.
