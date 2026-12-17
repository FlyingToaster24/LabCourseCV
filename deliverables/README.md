# Deliverables for the poster and the video (state 16 Dec 2026)

Everything here is a snapshot made from `results/results.csv` on 16 Dec. If numbers change later (final model,
Phase 4 hardware), re-run the commands in the repo README and copy the figures again; **the CSV wins** over this file.

Submission (course page): A0 poster as PDF + PPTX (template: Moodle "Poster Template.pptx"), and a video:
MP4, no sound, max 120 s, ideally 2–3 slides. Upload by 22 Jan 23:59, poster session 29 Jan.

## Headline numbers (test set, 6,300 tiles)

| | Baseline | M2 tuned | M4 pruned 50 % |
| --- | --- | --- | --- |
| FP32 top-1 | 91.10 % | **93.70 %** | 92.27 % |
| Full INT8 top-1 | 90.22 % | **93.08 %** | 91.27 % |
| INT8 file (gzipped) | 2.8 MB (2.27) | 2.8 MB (2.26) | 2.8 MB (1.70) |
| CPU latency FP32 / INT8 | 5.4 / 3.7 ms | 6.2 / 3.7 ms | 6.1 / 3.7 ms |
| Mean accuracy under corruptions, INT8 | 71.6 % | 72.0 % | 67.6 % |

Latency: TFLite, batch 1, 1 thread, one machine (2-vCPU x86 cloud VM), one session. FP32 latencies of the three
(identical) architectures differ only by machine noise: read them as "about 5.5–6 ms".

**Preliminary recommendation: M2 tuned + full INT8** (93.1 %, 2.8 MB, 3.7 ms): meets every mission target.
Open: blur robustness, and the final model with augmentation (M1 + M2), which still needs a GPU run.

## Figures (300 dpi PNG) → poster section

| File | Section | Message |
| --- | --- | --- |
| `figures/01_baseline_training_curves.png` | Baseline | Two-phase fine-tuning, early stop |
| `figures/02_baseline_confusion_test.png` | Baseline | Where the baseline fails |
| `figures/03_m2_learning_rate_sensitivity.png` | M2 | LR 1e-4 is the sweet spot |
| `figures/04_m2_training_curves.png` | M2 | Cosine schedule; train acc reaches 100 % → overfitting, augmentation should help |
| `figures/05_m4_pruning_sweep_val.png` | M4 | 50 % sparsity is free, > 70 % collapses; sparsity ≠ speed |
| `figures/06_m3_quantization_variants_test.png` | M3 | INT8: 3.3x smaller, −0.6 points (M2) |
| `figures/07_robustness_corruption_examples.png` | Robustness | What the 7 corruptions look like |
| `figures/08_robustness_accuracy_per_corruption.png` | Robustness | Blur is the weak spot; INT8 and pruning amplify it |
| `figures/09_accuracy_vs_latency_all_models.png` | Comparison / recommendation | The trade-off plot (bubble = size) |
| `figures/10_failure_cases_m2_int8_test.png` | Failure cases | Palace/church, airport/runway; mistakes made at ~100 % confidence |
| `figures/11_m2_int8_confusion_test.png`, `12_...top_confusions...` | Failure cases (backup) | Full confusion matrix, top pairs |
| `figures/14_m1_augmentation_val.png` | M1 / M2 | Validation top-1 per training recipe (fills in after the remaining runs) |

After the remaining training (`python scripts/run_remaining.py`, see `docs/TRAINING_ON_GPU_DESKTOP.md`) this folder
is refreshed automatically: final-model figures (10–15), tables, and `models/final_*.tflite`.

Deployment demo for the poster photo and the video: `deploy/web/` (`python deploy/web/serve.py`, open it on a phone,
press "Benchmark this device", take a screenshot or screen recording).

## Text drafts → `poster_text/`

`01_scenario.md`, `02_m2_hyperparameter_tuning.md`, `03_m3_quantization.md`, `04_robustness.md`,
`05_comparison_and_failures.md` (table, failure cases, recommendation), `06_m4_pruning.md`.
M1 (augmentation) and the final model have no text yet: their runs are in `notebooks/final_pipeline_colab.ipynb`.

## Tables → `tables/`

`comparison_test.csv` (every model and variant), `robustness_all_settings.csv` (every corruption and severity),
`failure_pairs_m2_int8_test.csv`, `pruning_sweep_val.csv`, `m2_validation_screen.csv`,
`results_snapshot_2026-12-16.csv` (full results.csv at this point).

## Models → `models/` (not in git, local copy only)

`m2_tuned_int8.tflite` (recommended), `m2_tuned_fp32.tflite`, `baseline_int8.tflite`, `m4_pruned50_int8.tflite`,
`classes.txt` (output index → class). Input: 224 x 224 RGB, raw pixels 0..255 (uint8 for the INT8 files; the
model rescales internally). Output: 45 class scores. Use these for the Phase 4 deployment and the demo recording.

## Video storyboard (120 s, no sound, 3 slides)

| Time | Slide | On screen |
| --- | --- | --- |
| 0–35 s | 1. Mission | Title, "Onboard scene tagging for Earth observation"; 4–6 example tiles with class names; mission targets (≥ 90 %, ≤ 5 MB, real time) |
| 35–85 s | 2. What we did | Baseline → M1 augmentation, M2 tuning, M3 INT8, M4 pruning as four boxes; then figure 09 (accuracy vs latency) with the chosen model highlighted; figure 07 strip for the robustness test |
| 85–120 s | 3. Result | Big numbers: 93.1 % · 2.8 MB · 3.7 ms; one line on blur robustness and failure cases (crop of figure 10); hardware photo / demo clip once Phase 4 is done |

Text must be readable without narration: one short sentence per element, 6–8 s per element. Export from PowerPoint
with "Export → Create a Video" (MP4), then check the length is ≤ 120 s.
