# Poster section: Comparison, failure cases, recommendation (draft, 16 Dec)

## Comparison (test set; latency as in the M3 section)

| Model | Top-1 | File | CPU latency | Mean corrupted |
| --- | --- | --- | --- | --- |
| Baseline FP32 | 91.10 % | 9.1 MB | 5.4 ms | 74.5 % |
| Baseline INT8 | 90.22 % | 2.8 MB | 3.7 ms | 71.6 % |
| M2 tuned FP32 | 93.70 % | 9.1 MB | 6.2 ms | 76.0 % |
| **M2 tuned INT8** | **93.08 %** | **2.8 MB** | **3.7 ms** | 72.0 % |
| M4 pruned 50 % FP32 | 92.27 % | 9.1 MB (5.2 MB gzipped) | 6.1 ms | – |
| M4 pruned 50 % INT8 | 91.27 % | 2.8 MB (1.7 MB gzipped) | 3.7 ms | 67.6 % |

Figure: `figures/comparison/accuracy_vs_latency.png`

## Failure cases (M2 tuned, INT8, test set)

| True class | Predicted | Tiles | Reverse direction |
| --- | --- | --- | --- |
| palace | church | 20 of 140 | 12 |
| commercial_area | church | 18 of 140 | 5 |
| church | palace | 12 of 140 | 20 |
| airport | runway | 12 of 140 | 0 |
| railway_station | railway | 8 of 140 | 7 |

- The errors are between classes that look alike from above: large ornate buildings (palace / church), and a
  scene versus its main part (an airport tile that shows mostly runway).
- The INT8 model makes these mistakes with **96–100 % confidence**, so a confidence threshold would not catch them.

Figures: `figures/hasan_m2_full_cosine_batch32_20epochs/failure_cases_int8_test.png`,
`confusion_int8_test.png`, `top_confusions_int8_test.png`

## Recommendation (preliminary, until the final model and the Phase 4 hardware numbers exist)

**M2 tuned + full INT8**: 93.1 % test accuracy, 2.8 MB, 3.7 ms per tile on CPU. It meets every mission target
(≥ 90 %, ≤ 5 MB, real time). Pruning is not worth it for deployment: the dense INT8 file is just as fast, and pruning
only shrinks the *gzipped* file while costing accuracy and robustness. Open risk: blur robustness (72 % mean
corrupted accuracy, 54 % under motion blur), to be addressed by the combined model with augmentation (M1 + M2).
