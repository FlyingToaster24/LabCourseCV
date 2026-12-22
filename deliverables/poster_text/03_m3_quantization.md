# Poster section: M3 Quantization (numbers from results.csv after the 18 Dec pipeline run)

Test set, 6,300 tiles. Latency: TFLite, batch 1, 1 CPU thread, median of 7 interleaved rounds of 200 runs, all models
timed in one session on one desktop CPU (18 Dec). The device numbers follow from the phone benchmark.

| Variant | Baseline top-1 | M2 tuned top-1 | Final (M1 + M2) top-1 | File size | CPU latency |
| --- | --- | --- | --- | --- | --- |
| FP32 | 91.10 % | 93.70 % | 94.21 % | 9.1 MB | 5.7 ms |
| FP16 weights | 91.14 % | 93.70 % | 94.21 % | 4.6 MB | 5.7 ms |
| Dynamic-range INT8 | 91.27 % | 93.44 % | 94.05 % | 2.6 MB | 6.3 ms |
| Full INT8, post-training (PTQ) | 90.22 % | 93.08 % | 93.08 % | 2.8 MB | 3.5 ms |
| **Full INT8, quantization-aware (QAT)** | 92.92 % | not run | **93.90 %** | **2.8 MB** | **3.5 ms** |

- Full INT8 makes the file **3.3x smaller** (9.1 → 2.8 MB) and inference **1.6x faster** (5.7 → 3.5 ms).
- Full INT8 with PTQ (calibrated on 300 training tiles) costs 1.1 points on the final model; quantizing only the
  weights (dynamic-range INT8) costs 0.2. The 1.1 points are above the 1-point limit in our plan, so we used
  quantization-aware training: 3 more epochs that simulate INT8 rounding. It ends **0.3 points** below FP32.
- **QAT also keeps the robustness.** Mean accuracy under corruptions of the final model: FP32 80.8 %, PTQ 76.2 %,
  QAT 80.0 %.
- QAT is also extra training. On the baseline it even beats FP32 (92.92 % vs 91.10 %), which quantization alone
  cannot do; the most likely reason is the extra fine-tuning (3 epochs at LR 1e-5).
- FP16 halves the file without losing accuracy but is not faster on a CPU, which computes in FP32.
- Dynamic-range INT8 is the smallest file but the slowest variant: activations are quantized again at run time.

Figure: `figures/comparison/quantization.png` (deliverables `06_m3_quantization_variants_test.png`)
