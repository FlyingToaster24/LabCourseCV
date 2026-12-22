# The four methods and the results

M1 and M2 change how the model learns. M3 changes how its numbers are stored. M4 removes some of its weights.

Accuracy is measured on the test set unless marked "val" (validation). "Corrupted" means the mean over the robustness suite described below.

## M1: Data augmentation

**Intuition.** We show the model altered copies of the training tiles, so it cannot rely on accidental details. A harbour is still a harbour when the tile is rotated, because an aerial image has no "up". Augmentation runs only during training and costs nothing on the device.

**What we did.** `src/augment.py` defines the changes. The sweep trained three variants, each with the baseline recipe:

- **Geometric:** flips, 90-degree rotations and zoom-in of up to 20 %.
- **Geometric + photometric:** also random brightness, contrast and saturation.
- **Geometric + photometric + MixUp:** also blends two tiles and their labels. With our strength (alpha 0.2), most blends stay close to one of the two tiles.

**What came out.** The baseline has 90.9 % val. The three variants reached 92.2, 92.2 and 92.9 % val. We picked the MixUp variant, which scores 93.1 % on test. For the float models, corrupted accuracy rose from 74.5 to 78.5 %.

**What it means.** The photometric part helps most where the corruption resembles it. Under the strongest haze, the baseline scores 61 % and geometric + photometric scores 86 %.

**What we cannot claim.**

- We cannot rank the three variants. They differ by 0.7 points, while the same geometric config gave 90.81 % and 92.22 % val in two runs.
- We cannot say M1 fixes everything. Under strong noise, the MixUp variant is worse than the baseline (33 % against 46 %). No preset contains noise or blur.

## M2: Hyperparameter tuning

**Intuition.** Hyperparameters are the settings we choose before training, such as the learning rate, which is the step size of each weight update. Large steps are fast but overshoot, and small steps are precise but slow. A **cosine schedule** uses both: the rate warms up briefly, then falls smoothly to almost zero.

**What we did.** Short runs on 2,048 training tiles screened the settings, and the promising ones were trained in full. The selected recipe, `configs/m2_best.yaml`, differs from the baseline in three ways:

- cosine schedule with one warm-up epoch and a peak rate of 0.0001
- batch size 32 instead of 64
- early stopping effectively off, so all 15 fine-tuning epochs run

**What came out.** 93.70 % FP32, against 91.10 % for the baseline. The same recipe with early stopping ended at epoch 13 and reached only 89.5 % val, below the baseline.

**What it means.** The schedule only pays off if it is allowed to finish. The validation loss gets worse in the middle, and early stopping mistakes that for the end.

**What we cannot claim.**

- "Batch 32 beats batch 64" is not supported. In full training the two differ by 4 tiles out of 6,300.
- "Adam beats AdamW" was never tested. `weight_decay` stayed at 0, which makes AdamW the same as Adam.
- "SGD is bad" is not supported. That run failed at about chance level.
- M2 is not more robust in every respect. As INT8 under the strongest defocus blur, it drops to 32 %, while the baseline keeps 50 %.

## M3: Quantization

**Intuition.** A weight is normally a 32-bit decimal number (FP32). Quantization stores it as one of 256 levels (INT8), like a ruler with 256 marks. The file shrinks about three times and integer arithmetic is faster, at the price of small rounding errors.

**Scale and zero point.** The **scale** is the distance between two marks. The **zero point** is the integer that stands for the real value 0. Suppose a layer's outputs lie between -1.0 and 3.0:

1. Scale = (3.0 - (-1.0)) / 255 = 0.0157.
2. Zero point = -128 + 1.0 / 0.0157, rounded to -64.
3. Store 0.5: 0.5 / 0.0157 is about 32, and 32 - 64 = **-32**.
4. Read it back: (-32 + 64) x 0.0157 = **0.502**. The rounding error is 0.002.
5. Store 5.0: it lies beyond the range, so it is cut to 127 and reads back as about 3.0. This is **clipping**.

A wide range makes every step coarser, and a narrow range clips more. This example is for layer outputs. For convolution weights, TFLite fixes the zero point at 0 and uses one scale per channel.

**What we did.** `src/export_tflite.py` writes the first four variants and `src/qat.py` writes the last one.

| Variant | What is stored | Final model, top-1 | File | CPU latency |
| --- | --- | --- | --- | --- |
| FP32 | everything as 32-bit float | 94.21 % | 9.1 MB | 5.7 ms |
| FP16 | weights as 16-bit float | 94.21 % | 4.6 MB | 5.7 ms |
| Dynamic | weights INT8, activations float | 94.05 % | 2.6 MB | 6.3 ms |
| Full INT8, PTQ | weights and activations INT8 | 93.08 % | 2.8 MB | 3.5 ms |
| Full INT8, QAT | the same, with fine-tuning | 93.90 % | 2.8 MB | 3.5 ms |

**Post-training quantization (PTQ)** converts a finished model. The activations (the outputs of each layer) depend on the image, so 300 training tiles are run through the model to measure their ranges. This is **calibration**, and no weight is trained.

**Quantization-aware training (QAT)** rounds the numbers during training ("fake quantization"), so the weights learn to tolerate the rounding. We run 3 extra epochs at a rate of 0.00001. `calibrate_ranges` first sets the ranges from 300 training tiles.

**What it means.** Only full INT8 is both small and fast. PTQ costs the final model 1.1 points on clean tiles, but 4.6 points on corrupted ones (80.8 to 76.2 %). QAT brings back most of both.

**What we cannot claim.**

- "Quantization improves accuracy" is wrong. The baseline after QAT (92.92 %) beats its own FP32 version (91.10 %), but it also had 3 more training epochs.
- QAT does not repeat the full recipe. `src/qat.py` keeps the augmentation of the base run but leaves out MixUp.
- The speed-up is measured on a desktop CPU. Other hardware can differ.

## M4: Pruning

**Intuition.** Many weights are close to zero and hardly affect the result. **Magnitude pruning** sets the smallest ones to exactly zero, and further training lets the others compensate. The share of zeros is the **sparsity**.

**What we did.** `src/prune.py` fine-tunes a trained model for 8 epochs. Sparsity follows a **polynomial schedule**: it rises quickly at first, when many weights are unimportant, and slowly near the target. It reaches the target after about 60 % of the steps, and the rest is recovery. We tested 30, 50, 70 and 80 % on the baseline, with two policies:

- **Standard** prunes all normal convolutions and the classifier. The depthwise convolutions stay whole, as they hold under 3 % of the weights.
- **XNNPACK** prunes only the 1x1 convolutions and stores them in a sparse format. XNNPACK is the CPU library inside TFLite.

**What came out.** On val, accuracy holds up to 50 %, drops at 70 % and collapses at 80 % (75 % for standard FP32). The 50 % pruned final model has 93.49 % after QAT, against 93.90 % unpruned. As PTQ, its gzipped INT8 file is 1.70 MB instead of 2.26 MB (QAT: 1.69 instead of 2.25 MB).

**Why zeros do not make a dense model faster.** The file still has a slot for every weight, and the processor still computes "0 times x". Only compression benefits, because repeated zeros zip well. A speed-up needs a sparse format and code that skips the zeros.

The XNNPACK policy provides both, and in our timing it worked for FP32 only. On Kevin's laptop, latency fell from 6.8 to 5.5 ms at 70 % and to 4.2 ms at 80 %. At 50 % there was no gain. INT8 did not speed up at any sparsity, and plain INT8 was faster anyway (2.9 ms).

**What we cannot claim.**

- "Pruning improves accuracy" is wrong. The pruned baseline gained about a point, but it also had 8 extra epochs. The final model, which was already well trained, lost 1.2 points in FP32.
- "Pruning up to 50 % is free" holds only for clean tiles. The pruned baseline (PTQ INT8) falls to 67.6 % corrupted, against 71.6 % unpruned.
- "Pruning makes the model faster" is wrong for our main, standard-pruned models.

## The combined final model

`final_v1` combines the M2 recipe with the best M1 augmentation, including MixUp. It has our highest clean accuracy, 94.21 % FP32. After QAT it becomes `qat_final`.

Its lead over M2 alone is 0.5 points in FP32, and as PTQ INT8 the two are level at 93.08 %. With one run each, this lead is not proven. The clearer argument for adding M1 is corrupted accuracy as PTQ INT8: 76.2 % against 72.0 %.

## The robustness suite

`src/robustness.py` damages 2,250 fixed test tiles (50 per class) in seven ways, at three severities. Every model sees identical images. The table shows the mean over the three severities, in %.

| Corruption | Stands for | Baseline PTQ | Final PTQ | Final QAT |
| --- | --- | --- | --- | --- |
| Gaussian noise | sensor noise | 70.3 | 69.1 | 70.4 |
| Motion blur | platform movement, jitter | 57.1 | 59.9 | 65.8 |
| Defocus blur | optics out of focus | 70.5 | 72.2 | 77.8 |
| JPEG | strong compression on the downlink | 78.8 | 80.3 | 83.4 |
| Low light | low sun, dark and flat image | 76.3 | 82.5 | 85.3 |
| Haze | atmosphere, thin cloud | 72.8 | 86.8 | 90.9 |
| Downsampling | higher altitude, coarser pixels | 75.6 | 82.4 | 86.5 |

**Motion blur is the weak spot.** Blur removes the fine edges and textures that separate many classes. At the strongest level, `qat_final` falls to 38 %. Strong noise is almost as bad, at 41 %, which is below the baseline INT8 model (47 %). The next step would be blur and noise augmentation.

These effects are simulated, with severities we chose. They do not prove how the model behaves on another satellite. For that we used a second dataset, see the next section.

## Another dataset: UC Merced

The models saw 1,900 aerial tiles from a second dataset (USA, 0.3 m per pixel) in the 19 classes that both datasets share. They were not retrained, and could still answer with any of the 45 classes.

| Model | Same 19 classes, our test set | UC Merced | Loss in points |
| --- | --- | --- | --- |
| Baseline, FP32 | 92.6 % | 75.9 % | 16.6 |
| Baseline, PTQ INT8 | 91.6 % | 73.6 % | 18.0 |
| Final, PTQ INT8 | 94.4 % | 84.4 % | 10.0 |
| Final, QAT INT8 | 95.2 % | 86.4 % | 8.8 |

The recommended model loses about half as much as the INT8 baseline. Dense residential (33 % correct, 22 of 100 tiles called medium residential) and river (40 %, 21 of 100 called wetland) cause most of the remaining loss. The border between dense and medium residential is not sharp, so the two datasets may label it differently. We did not check this.

## How to read the main figures

All files are in `deliverables/figures`.

**05, pruning sweep (val).** The x-axis is sparsity. The three panels show accuracy, gzipped size and latency. Solid lines are FP32 and dashed lines are INT8. Point at the cliff after 50 %, then at the flat blue latency line. *Trap:* the small rise at 30 % comes with extra training. The latency comes from Kevin's laptop, so do not compare it with figure 09.

![Pruning sweep](../../deliverables/figures/05_m4_pruning_sweep_val.png)

**06, quantization variants (test).** Left is accuracy per format, right is file size with the 5 MB target. Point at the dip at PTQ and the recovery at QAT. *Trap:* the accuracy axis starts at 88 %, so the dip looks larger than it is.

![Quantization variants](../../deliverables/figures/06_m3_quantization_variants_test.png)

**08, robustness (INT8).** One panel per corruption, with severity on the x-axis and accuracy on the y-axis. Compare the motion blur panel with the haze panel. The solid green line with circles is the final model without QAT, the dashed one with squares is its pruned version, and the dotted one with diamonds is `qat_final`. *Trap:* the values are INT8, so do not compare them with figure 13.

![Robustness per corruption](../../deliverables/figures/08_robustness_accuracy_per_corruption.png)

**09, accuracy against latency (test).** The top left is best, and a larger marker is a larger file. Point at the two vertical columns: format decides speed, and training decides accuracy. *Trap:* this is a desktop CPU, not the target device.

![Accuracy against latency](../../deliverables/figures/09_accuracy_vs_latency_all_models.png)

**10, failure cases (test).** Each row is one confused pair. The first tile is a correct example of the predicted class, and the orange tiles are mistakes of the recommended `qat_final`. *Trap:* it picks the most confident mistakes, so typical mistakes are less certain than these.

![Failure cases](../../deliverables/figures/10_failure_cases_final_int8_test.png)

**13, effect of M1.** It has the same layout as 08, but with float models. Point at haze and low light, where the two photometric variants stay clearly above the others. *Trap:* figure 08 shows INT8, so do not mix the values.

## Failure cases

The most frequent mistakes of `qat_final`, out of 140 test tiles per class:

| True class | Predicted | Tiles | Reverse mistake |
| --- | --- | --- | --- |
| palace | church | 18 | 10 |
| railway station | railway | 17 | 4 |
| church | palace | 10 | 18 |
| commercial area | church | 9 | 6 |
| desert | mountain | 8 | 3 |

These classes look alike from above. Church and palace are both large, ornate buildings, and a railway station is mostly tracks when seen from above. The most confident mistakes are over 95 % sure, so a confidence threshold does not catch them. It does catch most others: sending every tile below 90 % confidence to a person catches 78 % of the errors, but flags 14 % of all tiles.

## Recommendation against the mission targets

We recommend `qat_final`. It has the best clean and corrupted accuracy of all full INT8 files, at the same size and speed. Pruning costs 0.4 points clean and 1.6 points corrupted, so it is only worth it if the compressed upload size is the bottleneck.

| Target | Result | Status |
| --- | --- | --- |
| At most 5 MB as INT8 (course limit 20 MB) | 2.8 MB | met |
| At least 90 % top-1 | 93.90 % | met |
| Real time on the provided hardware | 3.5 ms on a desktop CPU | open, not measured on a device |
| Small drop under corruption | 94.7 % clean to 80.0 % on the same 2,250 tiles | partly met, weak under blur and noise |
| Small drop on another region | 86.4 % on UC Merced, 95.2 % on the same 19 classes of our test set | partly met, 8.8 points lower |

The size and accuracy targets are safe, even with a sampling error of about 0.6 points. Real-time operation on the device is still to be shown.
