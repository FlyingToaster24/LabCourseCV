# Deliverables for the poster and the video (state 18 Dec 2026, text updated 20 Dec)

Everything here is a snapshot made from `results/results.csv` after the full pipeline run on 18 Dec. If numbers
change later (Phase 4 hardware), re-run the commands in the repo README and copy the figures again; **the CSV wins**
over this file.

Submission (course page): A0 poster as PDF + PPTX (template: Moodle "Poster Template.pptx"), and a video:
MP4, no sound, max 120 s, ideally 2–3 slides. Upload by 22 Jan 23:59, poster session 29 Jan.

## Poster

`poster/poster_A0.pdf` and `poster/poster_A0.pptx` (A0 portrait, all text and charts editable). Both are built by
`python scripts/make_poster.py`, which reads every result from `results/`. The two files are not in git; run the script to
get them. Full author names go in the environment variable `POSTER_AUTHORS`. Changes made by hand in PowerPoint are lost when the script runs again, so stop using the script once you edit by hand.

- When `latency_device_ms` of `qat_final` (int8, test) is filled in, the poster shows that time instead of the desktop time.
- When `deploy/web/model.tflite` is the `qat_final` model, the demo sentence changes by itself.
- Images: `python scripts/poster_assets.py`. Header tiles and their predictions come from `qat_final`; the four mistakes and
  their counts come from `final_v1` INT8 (before quantization-aware training).

## Headline numbers (test set, 6,300 tiles)

| | Baseline | M2 tuned | Final (M1 + M2) | Final pruned 50 % |
| --- | --- | --- | --- | --- |
| FP32 top-1 | 91.10 % | 93.70 % | **94.21 %** | 92.97 % |
| Full INT8 top-1 (PTQ) | 90.22 % | 93.08 % | 93.08 % | 92.73 % |
| INT8 top-1 with QAT | 92.92 % | – | **93.90 %** | 93.49 % |
| INT8 file (gzipped) | 2.8 MB (2.27) | 2.8 MB (2.26) | 2.8 MB (2.26) | 2.8 MB (1.70) |
| CPU latency FP32 / INT8 | 5.7 / 3.5 ms | 5.7 / 3.5 ms | 5.7 / 3.5 ms | 5.7 / 3.5 ms |
| Mean accuracy under corruptions, INT8 PTQ / QAT | 71.6 / 77.3 % | 72.0 % / – | 76.2 / **80.0 %** | 76.1 / 78.4 % |

Latency: TFLite, batch 1, 1 thread, median of 7 interleaved rounds, every model on one machine in one session
(Alp's desktop CPU, 18 Dec). All models share the MobileNetV2 architecture, so the latency only depends on FP32 vs
INT8, not on the training recipe.

**Suggested recommendation: final model + quantization-aware INT8** (93.9 %, 2.8 MB, 3.5 ms, 80 % under
corruptions): meets every mission target and is the most robust INT8 model. Final call: Alper, after the Phase 4
hardware numbers. Note: the web demo (`deploy/web/`) still ships the final INT8 PTQ model (93.08 %).

## Figures (300 dpi PNG) → poster section

| File | Section | Message |
| --- | --- | --- |
| `figures/01_baseline_training_curves.png` | Baseline | Two-phase fine-tuning, early stop |
| `figures/02_baseline_confusion_test.png` | Baseline | Where the baseline fails |
| `figures/03_m2_learning_rate_sensitivity.png` | M2 | LR 1e-4 is the sweet spot |
| `figures/04_m2_training_curves.png` | M2 | Cosine schedule; train acc reaches 100 % → overfitting, augmentation should help |
| `figures/05_m4_pruning_sweep_val.png` | M4 | 50 % sparsity is free on the baseline, > 70 % collapses; sparsity ≠ speed (latencies from Kevin's MacBook, compare only within the figure) |
| `figures/06_m3_quantization_variants_test.png` | M3 | INT8: 3.3x smaller; QAT recovers most of the PTQ loss |
| `figures/07_robustness_corruption_examples.png` | Robustness | What the 7 corruptions look like |
| `figures/08_robustness_accuracy_per_corruption.png` | Robustness | Blur is the weak spot; augmentation and QAT reduce it |
| `figures/09_accuracy_vs_latency_all_models.png` | Comparison / recommendation | The trade-off plot (bubble = size) |
| `figures/10_failure_cases_final_int8_test.png` | Failure cases | Church/palace both ways, commercial area/church, wetland/lake, forest/meadow; often wrong with 87–97 % confidence |
| `figures/11_final_int8_confusion_test.png`, `12_final_int8_top_confusions_test.png` | Failure cases (backup) | Full confusion matrix, top pairs |
| `figures/13_m1_augmentation_robustness.png` | M1 / robustness | Augmentation buys robustness more than clean accuracy |
| `figures/15_final_model_training_curves.png` | Final model | Training curves of the combined model |
| `figures/10_..._m2_...`, `11_m2_...`, `12_m2_...` | (old, 16 Dec) | M2 failure cases; superseded by the final-model figures |
| `figures/14_m1_augmentation_val.png` | M1 / M2 | Validation top-1 per training recipe |

After the remaining training (`python scripts/run_remaining.py`, see `docs/TRAINING_ON_GPU_DESKTOP.md`) this folder
is refreshed automatically: final-model figures (10–15), tables, and `models/final_*.tflite`.

Deployment demo for the poster photo and the video: `deploy/web/` (`python deploy/web/serve.py`, open it on a phone,
press "Benchmark this device", take a screenshot or screen recording).

## Text drafts → `poster_text/`

`00_m1_augmentation.md`, `01_scenario.md`, `02_m2_hyperparameter_tuning.md`, `03_m3_quantization.md`,
`04_robustness.md`, `05_comparison_and_failures.md` (table, failure cases, recommendation), `06_m4_pruning.md`.
Updated to the 18 Dec numbers: `05` and `06`. Still on the 16/17 Dec numbers: `00` (M1), `03` (M3, latencies from
the cloud VM, no QAT rows) and `04` (robustness, no final-model rows): update them from `figures/comparison/` and
`tables/comparison_test.csv` before they go on the poster.

## Tables → `tables/`

`comparison_test.csv` (every model and variant), `robustness_all_settings.csv` (every corruption and severity),
`pruning_sweep_val.csv`, `m2_validation_screen.csv`, `results_snapshot_2026-12-18.csv` (full results.csv after the
final pipeline run). Older: `failure_pairs_m2_int8_test.csv`, `results_snapshot_2026-12-16.csv`. The failure pairs
of the final model are in `figures/final_v1/failure_pairs_int8_test.csv`.

## Models → `models/` (not in git, local copy only)

`scripts/run_remaining.py` copies the final TFLite files here on the machine that ran it (Alp's desktop); in git
only `classes.txt` is here. The INT8 files of the final candidates are also in git under `runs/final_v1/`,
`runs/prune_final_s50/` and `runs/qat_final/` (`model_int8.tflite`). Input: 224 x 224 RGB, raw pixels 0..255
(uint8 for the INT8 files; the model rescales internally). Output: 45 class scores, index → class in `classes.txt`.

## Video storyboard (120 s, no sound, 3 slides)

| Time | Slide | On screen |
| --- | --- | --- |
| 0–35 s | 1. Mission | Title, "Onboard scene tagging for Earth observation"; 4–6 example tiles with class names; mission targets (≥ 90 %, ≤ 5 MB, real time) |
| 35–85 s | 2. What we did | Baseline → M1 augmentation, M2 tuning, M3 INT8, M4 pruning as four boxes; then figure 09 (accuracy vs latency) with the chosen model highlighted; figure 07 strip for the robustness test |
| 85–120 s | 3. Result | Big numbers: 93.9 % · 2.8 MB · 3.5 ms (final model, QAT INT8; replace the latency with the Phase 4 device number); one line on blur robustness and failure cases (crop of figure 10); hardware photo / demo clip once Phase 4 is done |

Text must be readable without narration: one short sentence per element, 6–8 s per element. Export from PowerPoint
with "Export → Create a Video" (MP4), then check the length is ≤ 120 s.
