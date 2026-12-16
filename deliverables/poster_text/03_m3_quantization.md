# Poster section: M3 Quantization (draft, Alper, 16 Dec)

All numbers: test set (6,300 tiles), from `results/results.csv`. Latency: TFLite, batch 1, 1 CPU thread,
median of 7 interleaved rounds of 200 runs, all models on one machine in one session (2-vCPU x86 cloud VM;
the deployment hardware replaces this in Phase 4).

| Variant | Baseline top-1 | M2 tuned top-1 | File size | CPU latency |
| --- | --- | --- | --- | --- |
| FP32 | 91.10 % | 93.70 % | 9.1 MB | 5.4 / 6.2 ms |
| FP16 weights | 91.14 % | 93.70 % | 4.6 MB | 5.6 / 5.5 ms |
| Dynamic-range INT8 | 91.27 % | 93.44 % | 2.6 MB | 9.0 / 8.8 ms |
| Full INT8 (PTQ, 300 calibration tiles) | 90.22 % | 93.08 % | 2.8 MB | 3.7 / 3.7 ms |

- Full-integer INT8 shrinks the model **3.3x (9.1 → 2.8 MB)** and runs about **1.5x faster** on CPU (3.7 vs ~5.5–6 ms).
- It costs **0.9 points** on the baseline and only **0.6 points** on the tuned M2 model (93.7 → 93.1 %): below the
  1-point threshold in our plan, so quantization-aware training is optional. `src/qat.py` is ready for it.
- FP16 halves the file at no accuracy cost but is not faster on a CPU (it computes in FP32).
- Dynamic-range INT8 is the smallest file but the **slowest** variant on x86: activations are re-quantized at run time.
- Hidden cost found by the robustness suite: under corruptions, INT8 loses about **4 points** more than FP32
  (M2: 76.0 → 72.0 % mean corrupted accuracy), mostly under blur. See the robustness section.

Figure: `figures/comparison/quantization.png`
