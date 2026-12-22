# Architecture and code

## 1. The model, end to end

The model turns one aerial tile into 45 probabilities. `build_model` in `src/models.py` defines it in about ten lines.

| Step | Output shape | Parameters |
|---|---|---|
| Raw tile, values 0 to 255 | 224 x 224 x 3 | 0 |
| `rescale` | 224 x 224 x 3 | 0 |
| MobileNetV2 backbone | 7 x 7 x 1280 | 2,257,984 |
| `pool`, global average pooling | 1280 | 0 |
| `dropout`, 0.2 | 1280 | 0 |
| `classifier`, dense + softmax | 45 | 57,645 |
| Total | | 2,315,629 |

**Rescaling.** The backbone was pretrained on inputs between -1 and 1. The `Rescaling` layer computes pixel / 127.5 - 1. It sits inside the model, so Python, TFLite and the browser demo all pass raw pixels, and nobody can forget this step.

**The backbone.** It trades image size for meaning. Early layers see a large grid with few channels (edges, colours). Late layers see a small grid with many channels (roof patterns, runway shapes).

| Stage | Grid | Channels out |
|---|---|---|
| First convolution | 112 x 112 | 32 |
| First block | 112 x 112 | 16 |
| `block_1` to `block_2` | 56 x 56 | 24 |
| `block_3` to `block_5` | 28 x 28 | 32 |
| `block_6` to `block_12` | 14 x 14 | 64, then 96 |
| `block_13` to `block_16` | 7 x 7 | 160, then 320 |
| Last 1x1 convolution | 7 x 7 | 1280 |

There are 17 blocks. Three ideas make them cheap.

**Depthwise separable convolution.** A normal 3x3 convolution does two jobs at once: it looks at neighbouring pixels and it mixes channels. MobileNetV2 splits the jobs. A depthwise convolution looks at neighbours, one channel at a time. A 1x1 convolution then mixes the channels.

**Inverted residual.** Each block after the first starts narrow, expands to six times as many channels, filters there, and shrinks back. A classic residual block is wide, narrow, wide. This one is the reverse, hence "inverted". Where input and output have the same shape, a shortcut adds the input to the output (10 of the 17 blocks), so each block only learns a correction.

**Linear bottleneck.** ReLU6 cuts off everything below 0 and above 6. In a wide layer other channels still carry the lost information. In a narrow layer it is gone. So the last 1x1 convolution of each block has no ReLU6 after it.

**Worked example: `block_7`, 64 channels in, 64 out.** Convolution weights only:

- Expand, 1x1: 64 x 384 = 24,576
- Depthwise, 3x3: 3 x 3 x 384 = 3,456
- Project, 1x1: 384 x 64 = 24,576
- Total: 52,608

A normal 3x3 convolution in the middle would need 3 x 3 x 384 x 384 = 1,327,104 weights instead of 3,456. The block would be about 26 times larger. Batch normalization adds 3,328 parameters to the real block.

Almost all weights therefore sit in the 1x1 convolutions. The depthwise kernels hold only 64,224 weights, 2.8 % of the model. This is why M4 does not prune them.

**Pooling, dropout, head.** Global average pooling averages each of the 1280 maps over its 7x7 grid. It keeps "how much of this pattern is in the tile" and drops where it was. During training, dropout sets a random 20 % of these values to zero, so the head cannot rely on a few of them. At inference it does nothing. The head gives each class a weighted sum: 1280 x 45 weights + 45 biases = 57,645. Softmax turns the 45 sums into probabilities.

Check: 2,257,984 + 57,645 = 2,315,629, the `params` value in `results/results.csv`.

## 2. Two-phase transfer learning

The backbone already knows general image features from ImageNet. The new head starts random. Training everything at once would send large, random error signals into the good backbone. `src/train.py` avoids this with two phases.

| | Phase A | Phase B |
|---|---|---|
| Trains | head only | whole network (`unfreeze: all`) |
| Epochs | 5 | up to 15 |
| Learning rate | 1e-3 | 1e-4, ten times smaller |
| Schedule | constant | baseline constant; M2 and final cosine with 1 warm-up epoch |
| Batch size | 64 for the baseline, 32 for M2 and final | same |

**BatchNorm stays in inference mode.** BatchNorm normalizes values with a mean and a variance. In training mode it uses those of the current batch, which are noisy. `build_model` calls the backbone with `training=False`, so the stored ImageNet statistics are always used and never updated, even in phase B. BatchNorm's own scale and shift weights do still train in phase B. If asked: "The statistics are frozen, not the whole layer."

**Which checkpoint is kept.** `ModelCheckpoint` saves the phase B epoch with the lowest validation loss. That is not always the epoch with the highest accuracy. The baseline kept epoch 12 of 15 and stopped early with patience 3. M2 and final use patience 20, more than the 15 epochs, so the cosine schedule always runs to its end.

The validation set picks the epoch and the settings, so validation accuracy is slightly optimistic. The test numbers are the ones to quote.

## 3. Code tour, in the order data flows

| Step and file | In | Out | Open this | An examiner might ask |
|---|---|---|---|---|
| `src/config.py` | YAML file, `--set` overrides | one settings dictionary | `load_config` | What if a key is misspelled? It stops with an error. |
| `src/data.py` | split CSVs, JPEG tiles | batches, 224 x 224, values 0 to 255 | `make_dataset` | Is validation data augmented? No, only training data. |
| `src/augment.py` (M1) | a training batch | flipped, rotated, zoomed, recoloured, mixed batch | `build_augmenter`, `mixup` | Why rotate? Aerial tiles have no "up", so the label stays true. |
| `src/models.py` | settings, number of classes | Keras model | `build_model` | Where is the normalization? Inside the model. |
| `src/train.py` (baseline, M2) | settings, data | `runs/<exp_id>/` with `model.keras` | `main`, the two phase blocks | Which epoch do you keep? Lowest validation loss. |
| `src/prune.py` (M4) | a finished run | same layout, half the prunable weights zero | `apply_pruning` | Why is it not faster? The zeros are stored and computed like other values. |
| `src/qat.py` (M3) | a finished run | `model_int8.tflite` | `make_qat_model`, `calibrate_ranges` | What is new compared with PTQ? The network trains while feeling the rounding. |
| `src/export_tflite.py` (M3) | `model.keras` | FP32, FP16, dynamic or INT8 file | `convert` | What is calibration? 300 training tiles show the usual value ranges. |
| `src/evaluate.py` | one model file, one split | metrics, confusion matrix, one CSV row | `compute_metrics` | Do you test the real INT8 file? Yes, through the TFLite interpreter. |
| `scripts/latency_batch.py` | all TFLite files | latency rows | `benchmark` in `src/benchmark_latency.py` | What is the protocol? 1 tile, 1 thread, 50 warm-up runs, median of 200. |
| `src/robustness.py` | model, 2,250 test tiles | accuracy per corruption, one CSV row | `SEVERITIES`, `main` | Is it fair? Every model sees identical corrupted images. |
| `src/results.py` | one result | one line in `results/results.csv` | `append_row` | Can a row be overwritten? The code only appends. |
| `src/plot_compare.py`, `src/plot_pruning.py`, `src/plots.py` | results and run files | figures, tables | `table` in `src/plot_compare.py` | Which row counts? The newest per model, variant and split. |

Four details are easy to get wrong:

- **The split is our own.** `split_info.json` says `"source": "random"`, seed 42, stratified. The team plan names the standard Google split, but the script fell back to its random one. Comparisons with published numbers are therefore only approximate.
- **Tiles are resized, not cropped.** The originals are 256 x 256.
- **Corruptions come before the resize.** They act on the original tile, as a real sensor problem would.
- **Pruning and QAT flatten the model first.** TF-MOT cannot work inside a nested backbone, so `flatten_mobilenet_v2` rebuilds the same network as one flat list of layers. Here BatchNorm is fully frozen, including scale and shift.

`scripts/run_pipeline.py` chains train, evaluate, export and plot for one config. `scripts/run_remaining.py` ran the final pipeline on 18 December, stage by stage. It also made two choices by code, both on validation accuracy: the best M1 variant, and whether the combined model beats M2.

## 4. How one number travels

A complete run folder `runs/<exp_id>/` holds:

- `config.yaml`: every setting, defaults included.
- `history.csv`: one row per epoch, used for the training curves.
- `train_summary.json`: kept epoch, training time, parameter count.
- `model.keras`, and after export `model_<variant>.tflite` and `export.json`.
- `eval/`: metrics, confusion matrix, per-class scores, and the raw predictions in an `.npz` file.

A QAT run has no `model.keras`. Its result is the INT8 file plus `model_qat.weights.h5`.

Git ignores `runs/`, and only chosen files were added by force. `runs/baseline_v1/` is complete, so study that one. `runs/final_v1/`, `runs/prune_final_s50/` and `runs/qat_final/` hold only the INT8 file. `src.evaluate` still runs on those three: without `config.yaml` it reads the input size from the TFLite file (`run_settings`).

**Follow 93.90 %, the recommended model:**

1. `src/qat.py` fine-tunes `final_v1` and writes `runs/qat_final/model_int8.tflite`.
2. `src/evaluate.py` runs that file on 6,300 test tiles. 5,916 are correct, so top-1 is 0.939048.
3. `append_row` adds the line `qat_final, int8, test` to `results/results.csv`. Latency is still empty.
4. `scripts/latency_batch.py` times the file later. It copies the accuracy into a new line and adds the latency. This is why the same accuracy appears twice. The second line is not a second test.
5. `table` in `src/plot_compare.py` keeps the newest line and writes `figures/comparison/comparison_test.csv`.
6. `plot_bubbles` draws the point in `accuracy_vs_latency.png`.

Not every figure takes this path. Confusion matrices come from `eval/` in the run folder. The per-corruption chart reads `results/robustness/*.csv`. The mean over all corruptions is in `results/results.csv`.

## 5. Read the code in 45 minutes

Work in pairs and say each answer aloud before moving on.

1. **`configs/baseline.yaml`, then `configs/final_v1.yaml` (4 min).** Find the differences: batch size, augmentation, schedule, patience. The final run also got MixUp through `--set`, which overrides the YAML; the comment at the top of the file says so. The full command is in the `config` column of `results/results.csv`.
2. **`src/data.py`, `make_dataset` (6 min).** Follow the chain: read, cache, shuffle, decode, batch, augment. Why does caching come before augmentation? So every epoch gets fresh random changes.
3. **`src/models.py`, `build_model` (5 min).** Point at the five steps from section 1. Find `training=False`.
4. **`src/train.py`, `main` (9 min).** Read from "phase A" to the summary. Find the freeze, the second `compile` and the checkpoint rule.
5. **`src/augment.py`, `random_rot90` and `mixup` (4 min).** Note that MixUp blends images and labels with the same factor.
6. **`src/prune.py`, `apply_pruning` and `KeepBestAfterRamp` (5 min).** Why ignore early epochs? They have not reached 50 % zeros yet and would win unfairly.
7. **`src/export_tflite.py`, `convert`, then `src/qat.py`, `make_qat_model` (6 min).** Compare the INT8 settings in both files. Notice that `src/qat.py` never imports `build_mixer`: QAT runs without MixUp.
8. **`src/evaluate.py`, `compute_metrics` (3 min).** See how top-1, top-5 and macro-F1 come from the same predictions.
9. **`results/results.csv` (3 min).** Find both `qat_final` test lines and explain the difference.

You are ready when you can draw the table from section 1 without looking, explain `training=False` in one sentence, and trace one poster number back to its run.
