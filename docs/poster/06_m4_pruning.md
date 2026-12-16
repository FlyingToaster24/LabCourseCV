# Poster section: M4 Pruning (draft; Kevin's bullets from docs/HANDOVER.md, numbers checked against results.csv 16 Dec)

- Magnitude pruning (TF-MOT, polynomial schedule over 60 % of 8 fine-tuning epochs) of all conv/dense kernels of baseline_v1.
- Up to 50 % sparsity costs nothing: **91.3 % INT8 test accuracy** (baseline 90.2 %) with a **25 % smaller gzipped
  file** (1.70 vs 2.27 MB). The small gain comes from the extra fine-tuning epochs, not from pruning itself.
- Accuracy collapses past 70 % sparsity (75 % at 80 %).
- Plain sparsity does not make inference faster: the dense TFLite file runs at the same speed (3.7 ms INT8 for both).
- The XNNPACK policy (only 1x1 convs, sparse TFLite) speeds up FP32 inference by 18 % at 70 % and 37 % at 80 %
  sparsity, but costs accuracy, gives no speed-up for INT8 (XNNPACK's sparse kernels are float only), and its sparse
  INT8 files are larger.
- New 16 Dec: the pruned INT8 model is the **least robust** model we tested (67.6 % mean corrupted accuracy vs 71.6 %
  for the unpruned INT8 baseline), mostly under blur and coarser resolution.

Figure: `figures/pruning/pruning_val.png`
