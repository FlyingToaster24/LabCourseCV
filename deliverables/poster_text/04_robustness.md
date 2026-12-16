# Poster section: Robustness and domain shift (draft, 16 Dec)

Test: 2,250 test tiles (50 per class, fixed), 7 corruptions x 3 severities, identical images for every model
(`src/robustness.py`, results in `results/robustness/`). UC Merced (real domain shift) is coded but not run yet:
the dataset is not on our machines.

Mean accuracy over the 3 severities (clean accuracy on the same 2,250 tiles in the first column):

| Model | Clean | Noise | Motion blur | Defocus | JPEG | Low light | Haze | Coarser GSD | Mean corrupted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline FP32 | 91.6 | 70.0 | 61.3 | 74.5 | 80.8 | 78.8 | 77.9 | 78.2 | **74.5** |
| Baseline INT8 | 90.7 | 70.3 | 57.1 | 70.5 | 78.8 | 76.3 | 72.8 | 75.6 | **71.6** |
| M2 tuned FP32 | 94.3 | 73.9 | 60.9 | 70.9 | 84.8 | 80.7 | 80.4 | 80.1 | **76.0** |
| M2 tuned INT8 | 93.7 | 73.7 | 53.6 | 63.7 | 82.9 | 78.3 | 77.4 | 74.3 | **72.0** |
| M4 pruned 50 % INT8 | 92.4 | 70.1 | 46.6 | 56.9 | 80.8 | 75.7 | 75.5 | 67.5 | **67.6** |

- **Blur is the weak spot of every model**: motion blur at severity 3 leaves 15–32 % accuracy.
- Tuning (M2) helps against noise, JPEG, haze and low light (+2 to +4 points) but **not against blur**
  (defocus −3.6 points vs the baseline): the longer fine-tuning makes the model rely more on fine texture.
- INT8 and pruning each **amplify** the blur sensitivity: the pruned INT8 model loses 7 points mean accuracy
  against the unpruned INT8 baseline, although it is 0.7 points better on clean tiles.
- So clean accuracy alone would pick the wrong model for a platform with jitter; geometric/blur augmentation (M1)
  is the expected fix and is the next run on Colab.

Figure: `figures/comparison/robustness.png`
