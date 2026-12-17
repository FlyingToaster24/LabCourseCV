# Handover: project state

## Update 17 Dec 2026 (Alp)

- M1: Hasan ran `m1_geometric` (90.81 % val, same as the baseline). Only the results.csv row is on GitHub, not the
  model, so its test and robustness numbers come from the re-run in the pipeline below.
- **All remaining training is one command**: `python scripts/run_remaining.py` (M1 sweep, final model, pruning, QAT,
  robustness, latency, figures, deliverables, web demo). Setup for a GPU desktop: `docs/TRAINING_ON_GPU_DESKTOP.md`.
  The whole chain passed a smoke test on 17 Dec (tiny data, every step and figure).
- **Phase 4 (opened 17 Dec):** each group tells the chair which deployment device it wants; browser or own-phone
  deployment is allowed. Our group server (Moodle, "Group 5") is a JupyterLab with an RTX 2080 Ti and TF 2.21.
  A browser/phone demo with on-device benchmark is ready in `deploy/web/` (`python deploy/web/serve.py`).
- Plan checkboxes updated in `Mobile CV Lab Project Plan (NWPU-RESISC45).md`.

## Update 16 Dec 2026 (Alp)

| Area | State |
| --- | --- |
| M2 (Hasan) | Merged into main. Test set: **93.70 %** (Keras/FP32), INT8 93.08 %. Review notes in `docs/poster/02_m2_hyperparameter_tuning.md` (AdamW was not really tested, SGD run failed, gain needs the full cosine schedule) |
| M3 quantization | PTQ done for baseline and M2: FP32 / FP16 / dynamic / full INT8, test rows in results.csv. QAT code `src/qat.py` (checked end to end on a small subset), real runs in the Colab notebook |
| Robustness suite | `src/robustness.py` done (7 corruptions x 3 severities, 2,250-tile subset, UC Merced mapping). Run for baseline FP32/INT8, M2 FP32/INT8, prune_std_s50 INT8 |
| Latency | All TFLite files timed in one session on one machine (cloud VM, 7 interleaved rounds): rows marked "Claude cloud workspace" |
| Comparison table + plots | `src/plot_compare.py` -> `figures/comparison/` (accuracy vs latency, quantization, robustness) |
| Failure cases | `src/failure_cases.py`; M2 INT8 figure in `figures/hasan_m2_full_cosine_batch32_20epochs/` |
| Poster text | `docs/poster/03_m3_quantization.md`, `04_robustness.md`, `05_comparison_and_failures.md` |
| Still open (needs a GPU) | M1 sweep, combined final model, pruning it, QAT: all in `notebooks/final_pipeline_colab.ipynb`. Then re-run `scripts/latency_batch.py --repeats 7` and `src.plot_compare` |
| Still open (needs Phase 4) | Deployment on the course hardware, on-device latency, demo; UC Merced run (dataset needed) |

Everything for the poster and video is collected in `deliverables/` (see its README).

---

# Original handover: project state on 15 Dec 2026 (from Kevin to Alp)

Kevin's parts (M4 pruning, evaluation/latency scripts, comparison figures, failure cases, video, number check)
move to Alp. This file says what exists, what the numbers are, and what is still open. All numbers below are
copied from `results/results.csv`; if they ever differ, the CSV wins.

## 1. Status at a glance

| Area | State |
| --- | --- |
| Baseline v1 (MobileNetV2, ImageNet init) | Done. `runs/baseline_v1/` in git. Test top-1 91.10 %, INT8 90.22 % |
| Eval / latency / export scripts | Done (`src/evaluate.py`, `src/benchmark_latency.py`, `src/export_tflite.py`) |
| M4 pruning: code + sweep (standard and XNNPACK policy, 30/50/70/80 %) | Done. Rows in results.csv, figure in `figures/pruning/` |
| M4 best setting on the test set | Done: `prune_std_s50`, model in `runs/prune_std_s50/` (in git) |
| M1 augmentation, M2 tuning, M3 quantization | Nothing on GitHub as of 15 Dec (ask Denis, Hasan, Alp) |
| Robustness suite `src/robustness.py` (Denis) | Not on GitHub as of 15 Dec |
| Combined final model (Hasan, due 18 Dec) | Open |
| Prune final model (due 22 Dec) | Open: rerun the notebook with `prune.base_run=<final run>`, `sparsity=0.5` |
| Comparison table + accuracy vs latency plot (due 23 Dec) | Open |
| On-device measurements + failure-case analysis (due 12 Jan) | Open |
| Video (17 Jan), number check (19 Jan), upload (21 Jan, deadline 22 Jan 23:59), poster session (29 Jan) | Open |

## 2. M4 results (validation set, 0 % = baseline_v1)

| Policy | Sparsity | Keras top-1 | INT8 top-1 | INT8 gzipped MB | FP32 latency ms* |
| --- | --- | --- | --- | --- | --- |
| baseline | 0 % | 90.89 % | 90.11 % | 2.26 | 6.77 |
| standard | 30 % | 92.33 % | 92.27 % | 2.01 | 6.77 |
| standard | 50 % | 91.89 % | 91.44 % | 1.70 | 6.77 |
| standard | 70 % | 88.43 % | 87.65 % | 1.26 | 6.78 |
| standard | 80 % | 75.03 % | 71.29 % | 0.99 | 6.77 |
| XNNPACK | 30 % | 92.17 % | 91.83 % | 2.34 | 6.76 |
| XNNPACK | 50 % | 91.89 % | 90.56 % | 1.99 | 6.91 |
| XNNPACK | 70 % | 88.44 % | 83.56 % | 1.47 | 5.54 |
| XNNPACK | 80 % | 78.16 % | 75.33 % | 1.15 | 4.24 |

*Latency: TFLite via ai-edge-litert 2.4.1, 1 thread, batch 1, median of 200, all models timed in one session on
Kevin's MacBook Air (Linux VM, aarch64). INT8 latency is 2.9 ms for every model. Not comparable with the older
baseline rows (5.7 / 4.3 ms, Alp's Windows desktop).

Best setting, test set: `prune_std_s50` 92.27 % (Keras/FP32), 91.27 % INT8 at 1.70 MB gzipped, against
baseline 91.10 % / 90.22 % at 2.27 MB.

Suggested poster bullets (M4):
- Magnitude pruning (TF-MOT, polynomial schedule over 60 % of 8 fine-tuning epochs) of all conv/dense kernels.
- Up to 50 % sparsity costs nothing: 91.3 % INT8 test accuracy (baseline 90.2 %) with a 25 % smaller gzipped file
  (1.70 vs 2.27 MB). The small gain comes from the extra fine-tuning epochs, not from pruning itself.
- Accuracy collapses past 70 % (75 % at 80 %).
- Plain sparsity does not make inference faster; the dense TFLite file runs at the same speed.
- The XNNPACK policy (only 1x1 convs, sparse TFLite) speeds up FP32 inference by 18 % at 70 % and 37 % at 80 %
  sparsity, but costs accuracy and gives no speed-up for INT8 (XNNPACK's sparse kernels are float only), and its
  sparse INT8 files are larger. For an INT8 deployment, standard pruning at 50 % + INT8 is the better choice.

## 3. How to run things

Setup: `uv sync` (or `pip install -r requirements.txt`). TF 2.21 + tf_keras + TF-MOT 0.8.1.

- **Training on Colab:** open `notebooks/prune_sweep_colab.ipynb` in Colab (T4 is enough, about 25 min per pruning run).
  It clones this repo, rebuilds the dataset from Hugging Face `timm/resisc45` with the original file names (asserts
  that every path in `data/splits/*.csv` exists; baseline_v1 reproduces 90.89 % val exactly), and backs every run
  up to `MyDrive/labcoursecv_prune/`. For other experiments copy the notebook and change the sweep cell.
- **Prune the final model (22 Dec):** put Hasan's run in `runs/<final>/` (model.keras + config.yaml), then
  `python -m src.prune configs/prune.yaml --set prune.base_run=<final> --set prune.sparsity=0.5 --set exp_id=prune_final_s50`,
  `python -m src.evaluate prune_final_s50 --split test`, `python -m src.export_tflite prune_final_s50 --variants fp32 int8`,
  `python -m src.evaluate prune_final_s50 --split test --variant int8 --no-latency`.
- **Latency for the comparison table:** choose one machine and time everything there in one go:
  `python scripts/latency_batch.py --machine "<name>"`. It copies accuracy from the newest results.csv row and
  appends a row with `latency_pc_ms`. Re-time the baseline too, so every number comes from the same machine.
- **Figures:** `python -m src.plot_pruning --split val` (M4), `python -m src.plots <exp_id>` (curves, confusion
  matrix). The comparison plot for 23 Dec (accuracy vs latency, bubble = size, all variants) still needs writing.

## 4. Gotchas found on 15 Dec

- `runs/baseline_v1/model.keras` was saved on Windows; tf_keras then writes backslash keys into the weights file and
  the model does not load on Linux/macOS. `src.models.load_model` fixes this on the fly (verified: identical outputs to
  the exported FP32 TFLite file). The other direction (saved on Linux/Colab, loaded on Windows) is handled too.
- Colab Pro allows one GPU session at a time; the "too many sessions" dialog appears for a second notebook.
- In Colab, output of scripts started with `subprocess.run` is not shown; watch the Drive backup instead.
- The XNNPACK policy changes MobileNetV2's padding to symmetric (needed for sparse XNNPACK); the fine-tuning recovers it.
- The baseline's original latency rows (28 Nov) come from Alp's desktop and are not comparable with the new ones.

## 5. Files added on 15 Dec

`CLAUDE.md`, `docs/HANDOVER.md`, `notebooks/prune_sweep_colab.ipynb`, `scripts/latency_batch.py`,
`src/models.load_model`, `scripts/prune_sweep.py --no-latency / --latency-only`, `figures/pruning/`,
`runs/prune_std_s50/` (best M4 model, force-added), `results/latency_kevin-macbook-air-m-series-linux-vm.json`.
The other pruned runs (`prune_std_s30..s80`, `prune_xnn_s30..s80`) are on Kevin's Google Drive; ask him if you need them.
