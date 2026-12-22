# Poster section: M1 Data augmentation (numbers from results.csv after the 18 Dec pipeline run)

Setup: baseline recipe unchanged (constant LR 1e-4, early stopping patience 3, batch 64); only the training images are
augmented. Presets in `src/augment.py`, configs `configs/m1_*.yaml`. Augmentation costs nothing at inference.

| Variant | What it adds | Validation top-1 | Clean (robustness subset) | Mean corrupted |
| --- | --- | --- | --- | --- |
| Baseline | none | 90.89 % | 91.6 % | 74.5 % |
| Geometric | flips, 90° rotations, zoom (aerial tiles have no "up") | 92.22 % | 92.6 % | 75.2 % |
| + Photometric | brightness, contrast, saturation jitter | 92.16 % | 93.2 % | 78.2 % |
| **+ MixUp 0.2** | blends pairs of tiles and their labels | **92.90 %** | 93.5 % | **78.5 %** |

Validation: 6,300 tiles. Robustness subset: 2,250 test tiles, 7 corruptions x 3 severities. Float models.

- The best variant (geometric + photometric + MixUp) reaches **93.06 %** on the test set (baseline 91.10 %).
- **The main gain is robustness: +4.0 points** mean accuracy under corruptions (74.5 → 78.5 %).
- The gain is largest where the corruption resembles the augmentation: haze +10.4 points, low light +6.5, coarser
  resolution +6.5, defocus blur +4.7. Motion blur gains only 1.6 points and JPEG 1.1.
- It does not help everywhere: under sensor noise the MixUp variant is 3.0 points **worse** than the baseline
  (70.0 → 67.0 %). No variant was trained with noise or blur.
- The final model combines this variant with the M2 recipe.

## How far to trust the clean-accuracy differences (for questions, not for the poster)

The geometric variant was trained twice with the same config and seed: **90.81 %** (16 Dec) and **92.22 %** (18 Dec)
on validation. Two runs of one recipe therefore differ by about 1.4 points, so the order of the three variants
(92.2 / 92.2 / 92.9 %) is not proven by one run each. The robustness gain is larger and comes from several
corruptions at once, but it was also measured on one training run per variant.

Figures: `figures/comparison/m1_augmentation.png`, `figures/comparison/robustness_m1.png`
(deliverables `14_m1_augmentation_val.png`, `13_m1_augmentation_robustness.png`)
