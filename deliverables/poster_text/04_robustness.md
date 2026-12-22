# Poster section: Robustness and domain shift (numbers from the 16 and 18 Dec runs)

Test: 2,250 test tiles (50 per class, fixed), 7 corruptions x 3 severities, identical images for every model
(`src/robustness.py`, results in `results/robustness/`). Top-1 accuracy in %, mean over the 3 severities.

| Model | Clean | Noise | Motion blur | Defocus | JPEG | Low light | Haze | Coarser GSD | Mean corrupted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline FP32 | 91.6 | 70.0 | 61.3 | 74.5 | 80.8 | 78.8 | 77.9 | 78.2 | **74.5** |
| Baseline INT8 (PTQ) | 90.7 | 70.3 | 57.1 | 70.5 | 78.8 | 76.3 | 72.8 | 75.6 | **71.6** |
| Baseline INT8 (QAT) | 93.6 | 74.7 | 64.4 | 74.7 | 82.9 | 79.4 | 83.3 | 81.5 | **77.3** |
| M2 tuned FP32 | 94.3 | 73.9 | 60.9 | 70.9 | 84.8 | 80.7 | 80.4 | 80.1 | **76.0** |
| M2 tuned INT8 (PTQ) | 93.7 | 73.7 | 53.6 | 63.7 | 82.9 | 78.3 | 77.4 | 74.3 | **72.0** |
| M4 pruned 50 % INT8 (PTQ) | 92.4 | 70.1 | 46.6 | 56.9 | 80.8 | 75.7 | 75.5 | 67.5 | **67.6** |
| Final FP32 | 95.6 | 69.8 | 67.6 | 79.8 | 83.0 | 86.8 | 91.5 | 86.6 | **80.8** |
| Final INT8 (PTQ) | 94.0 | 69.1 | 59.9 | 72.2 | 80.3 | 82.5 | 86.8 | 82.4 | **76.2** |
| **Final INT8 (QAT)** | 94.7 | 70.4 | 65.8 | 77.8 | 83.4 | 85.3 | 90.9 | 86.5 | **80.0** |
| Final pruned 50 % INT8 (PTQ) | 93.5 | 66.3 | 58.5 | 72.9 | 82.8 | 82.9 | 87.3 | 82.4 | **76.1** |
| Final pruned 50 % INT8 (QAT) | 94.5 | 65.6 | 63.7 | 76.3 | 83.8 | 84.1 | 89.6 | 85.6 | **78.4** |

- **The recommended model (final, INT8 QAT) keeps 80.0 % on average**, against 71.6 % for the INT8 baseline
  (+8.4 points), and is less than 1 point below the uncompressed final model.
- **Tuning alone (M2) helps little:** FP32 74.5 → 76.0 %. It is worse than the baseline under defocus blur
  (−3.6 points). Adding augmentation (M1) brings the final model to 80.8 %.
- **Post-training INT8 costs robustness that the clean test does not show:** the final model loses 1.7 points on clean
  tiles but 4.6 points under corruptions. QAT wins back 3.8 of the 4.6 points.
- **Pruning the baseline cost robustness as well:** 71.6 → 67.6 % (INT8), although it is 1.7 points better on clean
  tiles. The pruned final model does not show this (76.1 vs 76.2 % with PTQ).
- **Weak spots that remain:** at the strongest level the recommended model falls to 38.0 % under motion blur and
  40.6 % under sensor noise. Noise got worse with our augmentation (M2 → final, FP32: 73.9 → 69.8 %); no variant
  was trained with noise or blur.

**UC Merced (real domain shift: other region and sensor, 19 shared classes): not measured yet.** The code is in
`src/robustness.py`; `notebooks/ucmerced_colab.ipynb` runs it. Until then, the poster must not claim a result for
imagery from another region.

Figures: `figures/comparison/robustness.png` (deliverables `08_robustness_accuracy_per_corruption.png`),
`figures/comparison/corruption_examples.png` (deliverables `07_robustness_corruption_examples.png`)
