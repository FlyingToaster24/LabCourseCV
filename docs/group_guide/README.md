# Start here

## The project in one minute

Our model looks at one aerial image tile and says which of 45 scene types it shows, for example airport, harbour or forest. The idea is a small satellite or drone that takes more pictures than it can send down, so it must recognise the useful ones on board.

We started from MobileNetV2, a small network made for phones, and tried four things. Better training settings (M2) and altered training images (M1) made it more accurate and more robust. Storing numbers in 8 bits (M3) made it about three times smaller and faster. Setting weights to zero (M4) only made the zipped file smaller.

We recommend the model called `qat_final`: the M1 and M2 recipe combined, then converted to 8 bits with quantization-aware training.

![Model overview](model_overview.png)

## How to use this guide

1. Read this page and look at the poster next to it (10 minutes).
2. Read your own speaking part and say it aloud.
3. Read [Methods and results](2_methods_and_results.md) for the three methods that are not yours.
4. Follow the 45-minute reading path in [Architecture and code](1_architecture_and_code.md) with the repository open.
5. Let someone ask you questions from [Likely questions](4_likely_questions.md) without looking at the answers.

## The numbers

This is the reference table for the whole guide. All numbers come from `results/results.csv`, state of 22 December 2026. If the file changes, correct this table first, then search the other chapters for the old value.

| Model | FP32 | INT8 after training (PTQ) | INT8 trained in (QAT) | Damaged images, PTQ | Damaged images, QAT |
| --- | --- | --- | --- | --- | --- |
| Baseline | 91.10 % | 90.22 % | 92.92 % | 71.6 % | 77.3 % |
| M2 tuned | 93.70 % | 93.08 % | not run | 72.0 % | not run |
| Final (M1 + M2) | 94.21 % | 93.08 % | **93.90 %** | 76.2 % | **80.0 %** |
| Final, half the weights zero | 92.97 % | 92.73 % | 93.49 % | 76.1 % | 78.4 % |

The first three number columns are accuracy on 6,300 test tiles. The last two are the average over 21 kinds and strengths of damage on 2,250 test tiles. On tiles from another dataset (UC Merced, 1,900 tiles, 19 shared classes), the recommended model gets 86.4 %, the baseline 73.6 % as INT8 after training and 75.9 % in FP32.

| | FP32 | INT8 |
| --- | --- | --- |
| File size | 9.1 MB | 2.8 MB |
| Time per tile, desktop CPU, one thread | about 5.7 ms | about 3.5 ms |

## Four sentences everyone must be able to say

- "Training decides the accuracy, the number format decides the speed." All our models have the same architecture, so they all take the same time in the same format.
- "Good accuracy on clean images does not mean the model is robust." Tuning alone hardly helped on damaged images; augmentation did.
- "Pruning did not make it faster, because the processor still multiplies by the zeros."
- "We trained each setup once, so we do not trust differences of about one point."

## What we have not shown

Say these before an examiner finds them.

- **No time on a device yet.** The 3.5 ms is from a desktop CPU. The course asks for a hardware deployment; running in the browser or on a phone is allowed.
- **It loses accuracy on another dataset.** On UC Merced the recommended model gets 86.4 %, against 95.2 % on the same 19 classes of our own test set. Dense residential (33 %) and river (40 %) fail most.
- **One training run per setup.** The same geometric augmentation setup gave 90.81 % and 92.22 % on validation in two runs.
- **Extra training is mixed in.** Pruning and QAT both add training epochs, so part of their gain is not the method itself.
- **Strong motion blur and strong noise break the model.** It is right for only 38 % and 41 % of tiles there.
- **The optimizer comparison does not count.** AdamW ran without weight decay, so it was the same as Adam, and the SGD run failed.

## Agree on this together

- [ ] Ask on 7 January whether the exam has a fixed talk length.
- [ ] If you measure the time on a device, update Yiğitalp's part 2 and questions 32 and 33.
