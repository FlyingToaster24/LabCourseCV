# Poster section: M4 Pruning (draft, updated 20 Dec; numbers checked against results.csv after the 18 Dec pipeline run)

Setup: magnitude pruning (TF-MOT, polynomial schedule over 60 % of 8 fine-tuning epochs, LR 5e-5) of all conv/dense
kernels. Sweep on baseline_v1 (standard policy and XNNPACK policy, 30/50/70/80 % sparsity, validation set), then the
best setting (standard, 50 %) applied to the combined final model.

## Sweep on the baseline (validation set, figure `figures/pruning/pruning_val.png`)

- Up to 50 % sparsity costs nothing on the baseline: 91.4 % INT8 val (baseline 90.1 %); on the test set 91.27 % INT8
  vs 90.22 %. The small gain comes from the extra fine-tuning epochs, not from pruning itself.
- Accuracy collapses past 70 % sparsity (71 % INT8 at 80 %).
- Plain sparsity does not make inference faster: the dense TFLite file runs at the same speed.
- The XNNPACK policy (only 1x1 convs, sparse TFLite) speeds up FP32 inference by 18 % at 70 % and 37 % at 80 %
  sparsity, but costs accuracy, gives no speed-up for INT8 (XNNPACK's sparse kernels are float only), and its sparse
  INT8 files are larger.
- Note: the sweep latencies in this figure were all timed on one machine in one session (Kevin's MacBook Air, Linux
  VM), not on the machine of the comparison table. Compare them only with each other.

## Pruning the final model (test set, `prune_final_s50`; FP32 = TFLite FP32 file)

| Model | FP32 top-1 | INT8 top-1 | INT8 file (gzipped) | Mean corrupted (INT8) |
| --- | --- | --- | --- | --- |
| Final model | 94.21 % | 93.08 % (PTQ) / 93.90 % (QAT) | 2.8 MB (2.26 / 2.25) | 76.2 % / 80.0 % |
| Final pruned 50 % | 92.97 % | 92.73 % (PTQ) / 93.49 % (QAT) | 2.8 MB (1.70 / 1.69) | 76.1 % / 78.4 % |

- On the stronger final model pruning is **not free**: it costs **1.2 points** in FP32 (94.21 → 92.97 %), but only
  **0.35 points** after full INT8 quantization (93.08 → 92.73 %) and 0.4 points with QAT (93.90 → 93.49 %).
- The gzipped file shrinks by **25 %** (2.26 → 1.70 MB). The raw .tflite file and the latency stay the same
  (2.8 MB, 3.5 ms INT8), because TFLite stores and runs the zeros densely.
- Robustness: with PTQ the pruned model is as robust as the unpruned one (76.1 vs 76.2 % mean corrupted accuracy);
  with QAT it is 1.6 points less robust (78.4 vs 80.0 %), mostly under noise.
- Takeaway: pruning only pays off when storage or download size (gzipped) is the bottleneck. For our mission the
  dense INT8 model already fits easily (≤ 5 MB), so pruning is a trade-off, not a win.

Figures: `figures/pruning/pruning_val.png` (deliverables `05_m4_pruning_sweep_val.png`)
