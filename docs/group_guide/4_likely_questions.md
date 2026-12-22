# Likely questions

The name in brackets is the person who answers first. Everyone should still be able to give the first two sentences of every answer. Numbers are test-set numbers unless the answer says validation.

## Scenario and dataset

### 1. What problem does your model solve? (Owner: Yiğitalp)
A small satellite or drone captures more image tiles than it can send down. Our model labels each tile on board with one of 45 scene types, so relevant scenes such as airports or harbours can be sent first. That is why the model must be small, fast and tolerant of bad images, not only accurate.

### 2. Why did you choose NWPU-RESISC45? (Owner: Yiğitalp)
It has 45 classes with 700 tiles each, so it is balanced and varied. The tiles are 256 x 256 RGB images from Google Earth, with a ground resolution of about 0.2 to 30 m per pixel. EuroSAT has only 10 classes and small tiles, so we expected less room to show an improvement there.

### 3. How did you split the data? (Owner: Yiğitalp)
We used 60 % for training, 20 % for validation and 20 % for testing: 18,900, 6,300 and 6,300 tiles. The split is random within each class with seed 42, and the file lists in `data/splits/` never change. It is our own split, not the published list, so comparisons with papers are only approximate.

### 4. Could a random split make your results too optimistic? (Owner: Yiğitalp)
Yes, it could. We only checked that no file is in two splits. Two different files could still show neighbouring or similar places, and then the test would be easier than a new region. We did not test for this. The dataset files give us no coordinates for a split by region, so we tested on a second dataset instead: on UC Merced the recommended model gets 86.4 %, against 95.2 % on the same classes of our own test set. A search for near-duplicates across the splits would be the next step.

## Architecture and training

### 5. How does MobileNetV2 work, in simple words? (Owner: Yiğitalp)
A normal convolution looks at space and mixes channels in one expensive step. MobileNetV2 splits this into a cheap depthwise convolution, which looks at space per channel, and a 1x1 convolution, which mixes channels. Its blocks widen the channels, filter them, then narrow them again, with a shortcut between narrow ends where the shapes match. We add average pooling, dropout and a 45-class output layer, which gives about 2.3 million parameters.

### 6. Why MobileNetV2 and not MobileNetV3 or EfficientNet-Lite? (Owner: Yiğitalp)
We did not yet know the target hardware, so we wanted the lowest risk. MobileNetV2 uses only standard operations that convert and quantize well. V3 adds squeeze-and-excite and hard-swish, which some accelerators support poorly. EfficientNet-Lite would also have been a good choice. We did not train either of them, so we cannot claim that MobileNetV2 is better.

### 7. Why 224 pixels? (Owner: Hasan)
The ImageNet weights we use were trained at 224 pixels, and our tiles are 256, so little detail is lost. Lower resolution would need less computation. In short validation runs, 160 and 192 pixels scored slightly lower, but those runs used only 2,048 training and 1,024 validation images, so the difference is not reliable. A full run at 192 pixels would be a good next speed experiment.

### 8. Why do you train in two phases? (Owner: Hasan)
The new output layer starts with random weights. If we trained everything at once, its large early errors could damage the useful ImageNet features. So we first train only the output layer for 5 epochs, then the whole network for up to 15 epochs with a ten times smaller learning rate. This is in `src/train.py`.

## M1: augmentation

### 9. Which augmentations did you use, and why are they valid? (Owner: Denis)
We compared geometric changes, geometric plus colour changes, and both plus MixUp. Aerial tiles have no fixed "up", so flips and 90 degree rotations keep the label. We also zoom in by up to 20 % and change brightness, contrast and saturation. Augmentation runs only in training, so it costs nothing at inference.

### 10. What does MixUp do? (Owner: Denis)
It blends two training images and blends their labels by the same share. The model learns that a mixed image deserves a mixed answer, which usually makes it less overconfident. The variant with MixUp had the best validation accuracy, 92.90 %, so we chose it for the final recipe. Its lead over the other variants is under 1 point with one run each, so it is not proven.

### 11. The same geometric config gave 90.81 % and 92.22 %. How do you explain that? (Owner: Denis)
Both are validation results from the same config and seed, from two separate runs on 16 and 18 December. A seed does not guarantee identical results on different setups, and early stopping can turn small differences into larger ones. We did not find the exact cause. The lesson is that run-to-run differences can exceed 1 point, so we do not rely on small gaps.

## M2: hyperparameter tuning

### 12. What did tuning change, and what did it bring? (Owner: Hasan)
The chosen recipe uses a cosine learning-rate schedule with one warm-up epoch, batch size 32 and no early stop. Baseline test accuracy rose from 91.10 % to 93.70 %. Batch size hardly mattered: full validation runs with 32 and 64 differed by only 4 tiles. The important part was running the whole schedule.

### 13. Why did you switch off early stopping? (Owner: Hasan)
With a cosine schedule, much of the improvement comes near the end, when the learning rate becomes small. With a patience of 3, the same recipe stopped at epoch 13 and scored below the baseline on validation. We ran all 20 epochs and still kept the weights with the lowest validation loss. So part of the gain is a longer training run, not only better settings.

### 14. Did you compare optimizers? (Owner: Hasan)
Not properly. We ran AdamW with weight decay left at zero, which makes it the same as Adam, and the results were identical. The SGD run failed at about chance level, so it says nothing about SGD in general. We would repeat AdamW with a real weight decay and SGD with its own learning-rate search.

## M3: quantization

### 15. What is INT8 quantization? (Owner: Yiğitalp)
We store numbers with 8 bits instead of 32. A scale and a zero point map each range of real values onto 256 steps. The file shrinks from 9.1 MB to 2.8 MB. It is not exactly four times smaller because some values, such as the biases, need more bits, and the file also stores the network structure.

### 16. Why is INT8 faster on your CPU? (Owner: Yiğitalp)
One processor instruction can handle several 8-bit values where it handles fewer 32-bit values, and less data moves through memory. In our test the time fell from about 5.7 ms to 3.5 ms per tile. It is not automatic, because it needs fast INT8 routines for the chip. Our dynamic-range version, with INT8 weights but float activations between layers, was slower than FP32.

### 17. What is the difference between PTQ and QAT? (Owner: Yiğitalp)
Post-training quantization converts a finished model and uses 300 training images to measure the activation ranges. Quantization-aware training simulates the rounding during extra training, so the weights can adapt to it. We ran 3 extra epochs at a very small learning rate. On the final model, PTQ gave 93.08 % and QAT gave 93.90 %, compared with 94.21 % in FP32.

### 18. How can QAT INT8 beat FP32 on the baseline? (Owner: Yiğitalp)
Rounding does not make a model smarter. QAT adds three training epochs with a lower learning rate, and the baseline still had room to improve. That is why the baseline went from 91.10 % in FP32 to 92.92 % with QAT. A fair test would give the FP32 model the same three epochs without fake quantization, and we did not run that.

### 19. Is QAT of the final model the same training recipe plus quantization? (Owner: Yiğitalp)
Not exactly. `src/qat.py` keeps the flips, zoom and colour changes, but it does not apply MixUp. So the QAT result also includes a small change in training data, besides the extra epochs. We would add MixUp to the script and rerun it to separate the effects.

## M4: pruning

### 20. What does pruning do, and what is it good for? (Owner: Kevin)
It sets the smallest weights to zero, because they usually matter least. We increase the share of zeros step by step and keep training so the other weights can adapt. Zeros compress well, so at 50 % the gzipped INT8 file drops from 2.26 to 1.70 MB, while the normal file stays at 2.8 MB. That helps if sending a model update is expensive, but we would not choose it for speed.

### 21. Why did pruning not make the model faster? (Owner: Kevin)
A zero is still a number in the matrix, and the normal routines still multiply by it. A speed-up needs a sparse format and routines that skip zeros. We tried that with the XNNPACK policy. FP32 got faster only at 70 to 80 % sparsity, where accuracy fell clearly, and INT8 did not get faster.

### 22. Why did pruning the baseline improve its accuracy? (Owner: Kevin)
Pruning included 8 more epochs of fine-tuning, and that extra training probably caused the gain. Up to 50 % the pruned baseline scored above the original on validation, but at 80 % accuracy collapsed. We did not train an unpruned control for the same 8 epochs. On the better-trained final model, pruning lowered FP32 accuracy from 94.21 % to 92.97 %, which supports this explanation.

## Benchmarking and statistics

### 23. How did you measure latency? (Owner: Kevin)
We time one image at a time on one CPU thread, with 50 warm-up runs and then the median of 200 runs. For the final table, all models ran in seven alternating rounds in one session on Yiğitalp's desktop computer. We time only the model, not image loading or resizing. These numbers compare the models fairly, but they are not phone or satellite numbers.

### 24. Why is latency the same for all your models? (Owner: Kevin)
They all have the same architecture and input size, so they do the same number of operations. Training changes the values of the weights, not the amount of work. Only the number format changes the speed here, so there is one time for FP32 and another for INT8. To go faster, we would need a smaller input, a narrower network or real structured pruning.

### 25. Why do you report macro-F1 as well as accuracy? (Owner: Kevin)
Accuracy counts correct tiles, while macro-F1 gives every class the same weight and also punishes false alarms. Our classes are balanced, so the two numbers are almost equal. It is a check that no class is badly neglected. On a real satellite the classes would not be balanced, and then it would matter much more.

### 26. Are your differences statistically significant? (Owner: Kevin)
Not all of them. At 94 % on 6,300 tiles, the 95 % interval is about plus or minus 0.6 points, and training randomness comes on top. The gain of about 3 points over the baseline is larger than both. The 0.5 points between the M2 model and the final model are not proven. We trained once per configuration, and we would use at least three seeds and a paired test on the same tiles.

### 27. Did you use the test set to choose your model? (Owner: Kevin)
Training never used it, and we chose the tuning recipe, the augmentation and the training checkpoints on validation. We did measure several finished models on the test set, and the poster compares them there. `qat_final` is also the best INT8 model we measured on validation, but only just ahead of its pruned version. The corruption average, which also supports our recommendation, uses test tiles too. So the test numbers may be slightly optimistic, and the validation numbers more so.

## Robustness and failure cases

### 28. How did you test robustness, and what did you find? (Owner: Denis)
We applied 7 image problems at 3 strengths, such as blur, noise and haze, to 2,250 test tiles, with identical images for every model. The recommended model averages 80.0 %, against 71.6 % for the baseline after normal INT8 conversion. Part of the gain is expected, because we trained with brightness and contrast changes, which are close to our haze and low-light tests. These are artificial effects, not real sensor data.

### 29. Where does the recommended model still fail under bad conditions? (Owner: Denis)
Strong motion blur leaves only 38 % and strong noise only 41 %. Under the strongest noise it is even worse than the baseline INT8 model, which reaches 47 %. We did not train with blur or noise. We would add mild versions of both and also test on real blurred images.

### 30. Did you test on data from another source? (Owner: Denis)
Yes, on UC Merced: 1,900 aerial tiles from the USA, in the 19 classes that both datasets share, without retraining. The recommended model gets 86.4 %, against 95.2 % on the same classes of our test set. The baseline as INT8 after training drops much more, from 91.6 % to 73.6 %. Two classes cause most of our loss: dense residential (33 %, often called medium residential) and river (40 %, often called wetland). The two datasets may draw the line between dense and medium residential differently, but we did not check that. It is one extra dataset, so it does not prove the model works everywhere.

### 31. What are typical mistakes, and can you reject them by confidence? (Owner: Kevin)
The most common mistake is a palace called a church (18 of 140 palace tiles), then a railway station called a railway (17 of 140). A threshold helps: sending every tile below 90 % confidence to a person catches 78 % of the errors and flags 14 % of all tiles. The tiles we keep are then 98.5 % correct. But some mistakes are over 95 % sure, and no reasonable threshold catches those. We measured this on the test set, so a real threshold should be chosen on validation data.

## Deployment and recommendation

### 32. Which model do you recommend, and why? (Owner: Yiğitalp)
We recommend `qat_final`. It reaches 93.90 % at 2.8 MB, takes about 3.5 ms on our desktop CPU, and has the best corruption average of our INT8 models. It was also the best of the seven models we tested on UC Merced. It meets our targets of at least 90 % accuracy and at most 5 MB, and the course limit of 20 MB. The FP32 model is 0.3 points higher, which is within the uncertainty, but its file is three times larger and it is also slower. The speed on the real device must still confirm this choice.

### 33. What would change on a phone or a microcontroller? (Owner: Yiğitalp)
On a phone, INT8 should run well, but the time depends on the chip, the browser or app, heat and background load, so we must measure it there. Our browser demo runs the recommended model, but we have not measured its time on a phone yet. On a small microcontroller, working memory is the main problem: one layer output in MobileNetV2 already needs about 1.2 MB at 224 pixels. We would use a smaller input and a narrower network there.

## Code

### 34. How can someone reproduce a number on your poster? (Owner: Kevin)
Each experiment has a config file, the data split is fixed, and `src/evaluate.py` adds a row to `results/results.csv`. The main numbers come from that file, where the newest row for a model counts. A new training run can differ slightly even with the same seed. Not all trained weights are in the repository, so some models must be retrained or requested from us.

## Phrases for when you do not know

- "We did not test that. My guess is this, and we would check it with this experiment."
- "I do not know the exact number. It is in our results file, and I can look it up for you."
- "This was mainly another teammate's part. I can explain the idea, and they can give you the details."
- "The difference is too small for us to be sure, because we trained each model only once."
