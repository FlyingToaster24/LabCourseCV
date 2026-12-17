# Poster section: M1 Data augmentation (draft, 17 Dec; update after scripts/run_remaining.py)

Setup: baseline recipe unchanged (constant LR 1e-4, early stopping patience 3, batch 64), only the training data is
augmented; presets in `src/augment.py`, configs `configs/m1_*.yaml`.

| Variant | What it adds | Validation top-1 |
| --- | --- | --- |
| Baseline | none | 90.89 % |
| Geometric | flips, 90° rotations, zoom/crop (aerial tiles have no "up") | 90.81 % (Hasan, 16 Dec) |
| + Photometric | brightness, contrast, saturation, hue jitter | open |
| + MixUp 0.2 | blends pairs of tiles and their labels | open |

- So far: geometric augmentation alone does **not** change clean accuracy (−0.08 points, 5 tiles out of 6,300,
  i.e. noise). Its checkpoint came from epoch 11 of 14: early stopping ends training while augmented training
  is still improving, the same effect we saw for the cosine schedule in M2.
- What augmentation should buy is **robustness** (the blur and noise drops in the robustness section), not clean
  accuracy: `figures/comparison/robustness_m1.png` shows this once the runs exist.
- The final model combines the best M1 variant with the M2 recipe (full cosine schedule, no early stop).

Figures (after the runs): `figures/comparison/m1_augmentation.png`, `figures/comparison/robustness_m1.png`
