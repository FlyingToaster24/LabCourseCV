# Poster section: Comparison, failure cases, recommendation (numbers from results.csv after the 18 Dec pipeline run; UC Merced and failure cases 22 Dec)

## Comparison (test set, 6,300 tiles)

Latency: TFLite, batch 1, 1 CPU thread, median of 7 interleaved rounds, every model timed on one machine in one
session (Yiğitalp's desktop CPU, 18 Dec). These are desktop times, not device times. All models have the same
MobileNetV2 architecture, so FP32 runs at about 5.7 ms and INT8 at about 3.5 ms for every one of them.
Mean corrupted = mean accuracy over 7 corruptions x 3 severities on the 2,250-tile robustness subset.

| Model | Top-1 | File (gzipped) | CPU latency | Mean corrupted |
| --- | --- | --- | --- | --- |
| Baseline FP32 | 91.10 % | 9.1 MB (8.5) | 5.7 ms | 74.5 % |
| Baseline INT8 | 90.22 % | 2.8 MB (2.3) | 3.5 ms | 71.6 % |
| M2 tuned FP32 | 93.70 % | 9.1 MB (8.5) | 5.7 ms | 76.0 % |
| M2 tuned INT8 | 93.08 % | 2.8 MB (2.3) | 3.5 ms | 72.0 % |
| M1 best (geo + photo + MixUp), Keras | 93.06 % | – | – | 78.5 % |
| Final (M1 + M2) FP32 | 94.21 % | 9.1 MB (8.4) | 5.7 ms | 80.8 % |
| Final INT8 (PTQ) | 93.08 % | 2.8 MB (2.3) | 3.5 ms | 76.2 % |
| **Final INT8 (QAT)** | **93.90 %** | **2.8 MB (2.2)** | **3.5 ms** | **80.0 %** |
| Final pruned 50 % INT8 (PTQ) | 92.73 % | 2.8 MB (1.7) | 3.5 ms | 76.1 % |
| Final pruned 50 % INT8 (QAT) | 93.49 % | 2.8 MB (1.7) | 3.5 ms | 78.4 % |

- Tuning (M2: cosine schedule, batch 32 and longer training together) adds 2.6 points on clean tiles. Adding augmentation (M1) in the final model adds another 0.5 points,
  which is only 32 of 6,300 tiles and less than the difference between two runs of the same recipe (up to 1.4 points,
  see the M1 text), so it is not proof on its own. The gain under corruptions is clearer: **+4.8 points**
  (FP32 76.0 → 80.8 %).
- Full INT8 is 3.3x smaller and 1.6x faster than FP32. With post-training full INT8 the final model loses
  1.1 points; quantization-aware training wins back most of it (93.90 %, only 0.3 points below FP32) and keeps
  the robustness (80.0 vs 80.8 %).
- Pruning only shrinks the gzipped file (−25 %); it does not change speed or raw file size and costs 0.4 points.

Figure: `figures/comparison/accuracy_vs_latency.png` (deliverables `09_accuracy_vs_latency_all_models.png`)

## Failure cases (recommended model `qat_final`, INT8 QAT, test set)

384 of 6,300 test tiles are wrong. The most frequent mistakes:

| True class | Predicted | Tiles | Reverse direction |
| --- | --- | --- | --- |
| palace | church | 18 of 140 | 10 |
| railway_station | railway | 17 of 140 | 4 |
| church | palace | 10 of 140 | 18 |
| commercial_area | church | 9 of 140 | 6 |
| desert | mountain | 8 of 140 | 3 |

- The errors are between classes that look alike from above: large ornate buildings (church / palace), and tracks
  with or without a station building (railway station / railway).
- Church / palace is confused in both directions: from above the two classes are hardly separable without context.
- The model can be very confident when it is wrong: the four most confident mistakes are 91–99 % sure for
  palace → church and 96–99 % sure for railway station → railway. A confidence threshold would not catch these.
- A threshold does catch most other errors, at a price: sending every tile below 90 % confidence to a person catches
  78 % of the errors but flags 14 % of all tiles. The tiles that are kept are then 98.5 % correct.

Figures: `figures/qat_final/failure_cases_int8_test.png`, `confusion_int8_test.png`, `top_confusions_int8_test.png`
(deliverables `10_failure_cases_final_int8_test.png`, `11_final_int8_confusion_test.png`,
`12_final_int8_top_confusions_test.png`)

## Recommendation

**We recommend the final model (M1 augmentation + M2 tuning) with quantization-aware INT8 (`qat_final`).**

| Mission requirement | Target | Recommended model | Met? |
| --- | --- | --- | --- |
| Model size | ≤ 20 MB (course), ≤ 5 MB as INT8 | 2.8 MB | yes |
| Accuracy | ≥ 90 % top-1 on the test set | 93.90 % | yes |
| Latency | real time on the device | 3.5 ms per tile on a desktop CPU, 1 thread | open until the device is measured |
| Robustness | small drop under corruptions | 94.7 % clean → 80.0 % on average | partly: weak under strong blur and noise |
| Other region or sensor | small drop on UC Merced | 86.4 % on 19 shared classes (INT8 baseline 73.6 %) | partly: 8.8 points below the same classes on NWPU |

Why this model:

- **Against FP32:** 0.3 points less accuracy, but 3.3x smaller and 1.6x faster.
- **Against post-training INT8:** same size and speed, 0.8 points more accuracy, 3.8 points more robustness. The price
  is 3 extra training epochs, paid once.
- **Against the pruned version:** pruning makes only the compressed download smaller (2.2 → 1.7 MB gzipped). The model
  file and the speed stay the same, and it costs 0.4 points accuracy and 1.6 points robustness. It would be worth it
  only if every uploaded megabyte counts.

Limitations:

- No latency on the deployment device yet.
- On UC Merced, dense residential (33 %) and river (40 %) fail often.
- One training run per model. Differences below about 1.4 points can be chance.
- Strong motion blur (38.0 %) and strong sensor noise (40.6 %) remain weak spots. Training with blur and noise is the
  next step we would take.
- Some mistakes are made with high confidence, so confidence alone should not decide which tiles are discarded.
