# Poster section: Comparison, failure cases, recommendation (numbers from results.csv after the 18 Dec pipeline run)

## Comparison (test set, 6,300 tiles)

Latency: TFLite, batch 1, 1 CPU thread, median of 7 interleaved rounds, every model timed on one machine in one
session (Alp's desktop CPU, 18 Dec). These are desktop times, not device times. All models have the same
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

## Failure cases (final model, INT8 PTQ, test set)

The tiles were analysed on the PTQ version of the final model, not on the recommended QAT version.

| True class | Predicted | Tiles | Reverse direction |
| --- | --- | --- | --- |
| church | palace | 14 of 140 | 13 |
| palace | church | 13 of 140 | 14 |
| commercial_area | church | 11 of 140 | 7 |
| wetland | lake | 9 of 140 | 5 |
| forest | meadow | 8 of 140 | 2 |

- The errors are between classes that look alike from above: large ornate buildings (church / palace, and city blocks
  with a dome), open water in a marsh (wetland / lake), and dense green texture (forest / meadow).
- Church / palace is confused in both directions almost equally: from above the two classes are hardly separable
  without context.
- The model can be very confident when it is wrong: the four most confident mistakes are 91–94 % sure for
  church → palace and 87–97 % sure for palace → church. A confidence threshold would not catch these.
- A threshold does catch many other errors, at a price. On the baseline INT8 model (the test predictions we have in
  git), sending every tile below 90 % confidence to a person catches 70 % of the errors but flags 15 % of all tiles.

Figures: `figures/final_v1/failure_cases_int8_test.png`, `confusion_int8_test.png`, `top_confusions_int8_test.png`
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
| Other region or sensor | small drop on UC Merced | not measured yet | open |

Why this model:

- **Against FP32:** 0.3 points less accuracy, but 3.3x smaller and 1.6x faster.
- **Against post-training INT8:** same size and speed, 0.8 points more accuracy, 3.8 points more robustness. The price
  is 3 extra training epochs, paid once.
- **Against the pruned version:** pruning makes only the compressed download smaller (2.2 → 1.7 MB gzipped). The model
  file and the speed stay the same, and it costs 0.4 points accuracy and 1.6 points robustness. It would be worth it
  only if every uploaded megabyte counts.

Limitations:

- No latency on the deployment device yet.
- One training run per model. Differences below about 1.4 points can be chance.
- Strong motion blur (38.0 %) and strong sensor noise (40.6 %) remain weak spots. Training with blur and noise is the
  next step we would take.
- Some mistakes are made with high confidence, so confidence alone should not decide which tiles are discarded.
