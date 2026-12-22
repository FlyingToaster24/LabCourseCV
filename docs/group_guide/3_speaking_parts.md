# Speaking parts

## Running order

The exam information on Moodle does not give a talk length. It only says that the exam is a poster session on Fri 29 Jan 2027, 14:00 to 16:00, in Ottobrunn. We therefore plan a pitch of about 6 minutes and a 60-second version. Ask the course team on 7 Jan whether there is a fixed format, and change the times below if there is.

| Speaker | Topic | Time | Point at |
| --- | --- | --- | --- |
| 1. Yiğitalp | Mission, dataset, baseline | 45 s | Example tiles in the header, then the table "What it had to reach, and what it does" |
| 2. Hasan | M2 tuning, combined recipe | 90 s | "Better training settings add 2.6 points", then the final model in "All models compared" |
| 3. Denis | M1 augmentation, robustness | 90 s | "Varied training images make it sturdier", then "Haze costs little now, noise and motion blur still hurt" |
| 4. Kevin | M4 pruning, how we measured | 90 s | "Half the weights can go, but speed stays the same", then "It confuses lookalikes" |
| 5. Yiğitalp | M3 quantization, recommendation | 45 s | "INT8 is a third of the size and 1.6 times as fast", then "We choose the model trained for INT8" |

We tell it in this order because each part raises the question that the next part answers: tuning makes the model better on clean tiles, augmentation makes it steadier on damaged ones, pruning and quantization try to make it cheaper, and the recommendation picks a winner.

Yiğitalp speaks twice, but both turns together are as long as one turn of the others. The headings in the table are those of poster version 1 (22 December); check them against the printed version.

The scripts are a starting point. They fit the times at a normal speaking pace; if you speak slowly, 100 seconds is fine. Change the words until they sound like you, but keep the numbers and the cautious sentences. If an examiner interrupts, answer the question, then continue with your next sentence. Nobody needs to restart.

## Yiğitalp, part 1: mission, dataset, baseline

### Script

"Imagine a small satellite that takes far more pictures than it can send to Earth. If it can recognise a scene on board, it can send the important tiles first.

So we need a small, fast classifier. Our targets are at least 90 percent accuracy and a file below five megabytes.

Our dataset has 31,500 aerial tiles in 45 classes, for example airport, harbour and forest. We train on 60 percent and keep the rest for validation and testing.

We start from MobileNetV2, a network built for phones, already trained on everyday photos. Our baseline gets about 91 percent on the test tiles. Everything you hear next is compared with that model."

### Handover

"Hasan will show you what better training alone can do."

### If you forget everything, say this

"A satellite cannot send every picture, so we built a small model that recognises the scene on board."

## Hasan: tuning and the combined recipe

### Script

"In this part we kept the network exactly the same and only changed how we train it.

We first ran many short tests to find good settings. The learning rate mattered a lot. It decides how big each correction is while the model learns. If the steps are too big, the model loses what it already knows.

Our best recipe starts fine-tuning with a short warm-up, and then makes the steps smaller and smaller until the end. This is called a cosine schedule.

One result surprised us. When we stopped training early, as in the baseline, the same recipe ended up below the baseline. The model needs the last epochs, when the steps are very small. So we let it run for all 20 epochs.

This took the test accuracy from about 91 to almost 94 percent, with no extra cost when the model runs.

Then we combined this recipe with the best data augmentation and trained the final model. It reaches about 94 percent. That is only half a point more than tuning alone, and we trained each setup with one random seed. So we do not claim that this small step is real. The reason to combine them is a different one: the model also has to work when the picture is bad."

### Handover

"Denis will show you exactly that, so let us look at the damaged images."

### If you forget everything, say this

"The same network gets about two and a half points better just by training it with a better schedule, and we have to let that schedule finish."

### Explain without notes

1. **Why the schedule has to finish.** With large steps the validation loss goes up and down. It settles only when the steps get small. Early stopping saw the rise and quit too soon. The settings are in `configs/m2_best.yaml` and the schedule is built by `make_lr` in `src/train.py`.
2. **Why training has two phases.** The new classification layer starts with random weights and would send bad corrections into the pretrained network. So we train only that layer for 5 epochs, and then the whole network for 15 epochs.
3. **What the tuning does not prove.** We chose settings on validation and report the test set. The AdamW runs had weight decay set to zero, so they were the same as Adam. The SGD run failed. We cannot say that Adam is better than either of them.

## Denis: augmentation and robustness

### Script

"A real camera in the air does not always take a clean picture. There is haze, blur, noise and compression. So we damaged our test tiles in seven ways, each at three strengths, and tested the models again without retraining them.

The compact baseline falls from about 90 percent on normal test tiles to about 72 percent on damaged ones. And here is the important point: tuning alone did not change that. The tuned model was better on clean tiles, but it still got about 72 percent on damaged ones.

Augmentation helps here. During training we flip, turn and zoom the tiles, because a picture from above has no fixed top. We also change brightness, contrast and colour. And we sometimes blend two tiles together, which is called MixUp.

With this, the final model in the same compact format gets about 76 percent on the damaged tiles. The version we recommend reaches 80. Yiğitalp will explain the difference.

The biggest gain is under haze. This makes sense, because haze lowers the contrast, and we trained with changing contrast. But strong motion blur and strong noise are still a problem. At the highest strength, the model is wrong more often than right.

These are simulated effects. So we also tested tiles from another dataset, without new training. There the recommended model gets 86 percent, and the compact baseline gets about 74."

### Handover

"Now we have a better and more stable model. Kevin asks whether we can also remove parts of it."

### If you forget everything, say this

"Good accuracy on clean images does not mean the model is robust; augmentation helped a lot with haze, but strong motion blur and noise are still hard."

### Explain without notes

1. **How the test works.** We use 2,250 test tiles, 50 per class, with 7 kinds of damage at 3 strengths. Every model sees identical images. The reported number is the average of the 21 results. The code is `src/robustness.py`.
2. **Why a flip or a 90-degree turn keeps the label.** An airport seen from above is still an airport after a turn. For a photo of a street, an upside-down picture would be strange. The presets are in `src/augment.py`, and they run only during training.
3. **Why haze improves and noise does not.** Our contrast and brightness changes look a bit like haze, so the model has practised for it. We never added noise in training, and the average noise result hardly changed. Under the strongest noise it even got worse. The explanation is plausible, but we did not test it separately.

## Kevin: pruning and how we measured

### Script

"A neural network has millions of weights, and many of them are very small. Pruning asks: what happens if we set the smallest ones to zero?

We did this step by step, while the model kept training, so it could repair the damage. We tried it on the baseline first. Up to half of the weights could go without losing accuracy on clean tiles. After 70 percent it breaks down quickly.

Then we pruned the final model by half. The compact version lost less than half a point. But we gained less than you might expect. The file itself stays the same size, because it still stores every zero. It only gets smaller when we zip it, by about a quarter. And it is not faster, because the processor still multiplies by all those zeros. So pruning is useful for sending an update to a satellite, but not for speed.

To make the comparison fair, we timed all models on the same computer, in one session, using one processor thread.

We also looked at the mistakes. The model mixes up church and palace, or a railway station and a railway. From above, these really look similar.

One limit is important: we trained each setup once, so differences below about one point may be luck."

### Handover

"Pruning did not make the model faster. Yiğitalp will show you what did."

### If you forget everything, say this

"We can set half of the weights to zero and lose very little accuracy, but the model gets smaller only when zipped, and it does not get faster."

### Explain without notes

1. **Why zeros do not save time.** A normal TFLite file stores all weights and the processor uses all of them. Skipping zeros needs a special sparse format and special code. We tried that too: it sped up the 32-bit model only at 70 percent zeros or more, where accuracy was already lower. See `src/prune.py`.
2. **How we time a model.** One image at a time, one thread, 50 warm-up runs, then the median of 200 runs. The first runs are slow, and the median ignores single slow runs. For the final table all models took turns for 7 rounds. See `src/benchmark_latency.py` and `scripts/latency_batch.py`.
3. **How sure the numbers are.** With 6,300 test tiles, the sampling error alone is about plus or minus 0.6 points at 94 percent. Two training runs of one identical setup differed by more than one point on validation. Pruning also adds training epochs, so a small gain after pruning can come from the extra training.

## Yiğitalp, part 2: quantization and recommendation

### Script

"What made it faster was quantization. We store each weight in 8 bits instead of 32. The file shrinks from about nine to under three megabytes. On a desktop processor, one tile takes about three and a half milliseconds instead of almost six.

Rounding costs some accuracy. So we train three more epochs while the model already feels the rounding. After that we have about 94 percent on clean tiles and 80 on damaged ones. Part of that may simply come from the extra training.

This is the model we recommend. It meets our accuracy and size targets. We have not timed it on a small device yet."

### Closing sentence

"Thank you. Please ask any of us, about any part."

### If you forget everything, say this

"We recommend the final model in 8 bits, trained with the rounding included: about 94 percent accuracy in under three megabytes."

### Explain without notes

1. **What 8 bits means.** Each number is rounded to one of 256 steps, like measuring with a coarser ruler. To set the steps for the activations, the converter looks at 300 training images. This is in `src/export_tflite.py`.
2. **PTQ and QAT.** Post-training quantization rounds a finished model. Quantization-aware training simulates the rounding while the model still learns, so the weights can adapt. This is in `src/qat.py`. It uses the same flips and colour changes as the final model, but not MixUp.
3. **Why MobileNetV2 is small.** A normal convolution looks at the neighbourhood and mixes the channels in one expensive step. MobileNetV2 splits this into two cheap steps: a depthwise convolution and a 1x1 convolution. The model is built in `src/models.py`.

If we have on-device results by 29 Jan, replace the last sentence of the script with the measured number and the device name. The browser demo in `deploy/web` runs the recommended model.

## The 60-second version

Everyone learns this one. Use it when a visitor has little time, or when an examiner says "just give me the short version".

"A small satellite takes more pictures than it can send to Earth. We built a model that recognises the scene on board, so the important tiles go first. It knows 45 kinds of scenes, like airports, harbours and forests.

We started with MobileNetV2 at 91 percent accuracy and tried four things. Better training settings gave the biggest gain on clean images. Data augmentation helped with bad images, especially haze. Pruning made the zipped file smaller, but not faster. Storing the weights in 8 bits made the model about three times smaller and clearly faster.

Our recommended model gets about 94 percent, in under three megabytes. On damaged images it gets 80 percent. Strong motion blur and noise are still a problem, and we trained each setup only once, so we do not trust very small differences."

Point at the example tiles, then at the INT8 panel, then at the damaged images.

## If someone is absent

| Absent | Who covers | Why |
| --- | --- | --- |
| Yiğitalp | Hasan opens; Kevin closes with quantization and the recommendation | Hasan knows the training from the start; Kevin already explains size and speed |
| Hasan | Yiğitalp, directly after the opening | The tuned recipe is a change to the baseline Yiğitalp has just introduced |
| Denis | Hasan, directly after tuning | The final recipe already contains the augmentation |
| Kevin | Yiğitalp, directly before quantization | Pruning and quantization both answer "can we make it cheaper?" |

The person who covers uses the full script of the absent person if time allows. If time is short, they say the "if you forget everything" sentence, one limitation, and the handover. If two people are absent, the other two start with the 60-second version and then each explain two methods at the poster.

## Rehearsal plan

| Date | What we do | Done when |
| --- | --- | --- |
| By Thu 7 Jan | Everyone reads their own script aloud three times and changes words that feel strange | Nobody stumbles over a sentence |
| Thu 7 Jan, lab session 14:00-16:00 | Ask about the talk format. First run together with notes, using the poster draft | We know the format and our real times |
| Thu 14 Jan, lab session 14:00-16:00 | Second run without notes, if possible with a tutor listening. Write down every question | Each person stays within 100 seconds; every question has an owner |
| Thu 21 Jan, lab session 14:00-16:00 | Swap test, see below. Last check of spoken numbers against the poster | Everyone passes the swap test |
| Fri 22 Jan, 23:59 | Deadline for poster and video on Moodle. One person uploads one .zip; our plan is to do it on Thu 21 Jan evening | A second person has opened the uploaded file |
| Wed 27 Jan | Full rehearsal: 6-minute version twice, 60-second version once per person, then 15 minutes of questions | Total time is under 6 and a half minutes |
| Fri 29 Jan, 14:00-16:00 | Poster session in Ottobrunn. Meet 45 minutes earlier and run only the handovers | |

After the upload the chair prints the poster, so plan as if it cannot change. If a number is wrong after 22 Jan, agree on one sentence that corrects it, and all four say the same thing.

### Swap test

Stand at the poster, or at a printed A3 copy. Explain the part of the person in the table for 90 seconds, using only the poster. Then the owner asks one of their three "explain without notes" points.

| You | Explain the part of | Then swap to |
| --- | --- | --- |
| Yiğitalp | Denis (augmentation, robustness) | Hasan |
| Hasan | Kevin (pruning, measurement) | Denis |
| Denis | Yiğitalp (quantization, recommendation) | Kevin |
| Kevin | Hasan (tuning, combined recipe) | Yiğitalp |

You pass if all four answers are yes:

- Did you say what was changed, and why?
- Did you give one result that is on the poster?
- Did you say one limitation without being asked?
- Did the owner find no wrong statement?

If you do not pass, the owner explains it again in two minutes and you try once more. Do the first swap on 21 Jan and the second on 27 Jan. The fourth person's part comes from the 60-second version, which covers all methods.
