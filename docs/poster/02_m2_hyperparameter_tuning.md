# M2 — Hyperparameter tuning and regularization

- We screened 15 initial settings and ran six short follow-ups. Each run used 2,048 training images and 1,024 validation images, with two classifier epochs and two fine-tuning epochs.
- In the constant learning-rate comparison, `0.0001` scored **74.71%**, the highest of the three rates tested. We used it as the peak fine-tuning rate for the cosine schedule.
- The selected MobileNetV2 used **Adam, cosine decay with one warm-up epoch, batch size 32, and 20 epochs**. It trained the classifier for five epochs and fine-tuned the full backbone for 15.
- The saved model reached **93.44% top-1 on 6,300 validation images**, up **2.56 percentage points** from the **90.89%** baseline. Its checkpoint came from epoch 18, when validation loss was lowest (**0.2816**).
- On the **test set** it reaches **93.70%** (baseline 91.10%). This is the number for the poster.
- The gain needs the **whole cosine schedule**. With the baseline's early stopping (patience 3), the same recipe stopped at epoch 13 and reached only **89.46%**, below the baseline: validation loss rises in the middle of the schedule and only falls once the learning rate has decayed (epochs 14 to 18). The gain over the baseline therefore belongs to the cosine schedule, batch size 32 and longer training together, not to the learning rate alone.
- The full batch-size-64 run reached **93.38%**. Batch size 32 got four more images right on the shared validation set (0.06 percentage points), so the two batch sizes are equivalent within noise.

![Top-1 validation accuracy at three constant fine-tuning learning rates](../../figures/m2/learning_rate.png)

*Learning-rate sensitivity on the 1,024-image validation subset. Adam, batch size 64, and the four-epoch training budget were fixed.*

[Short-run results](../../results/m2/validation_screen.csv) · [Full comparison](../../results/m2/full_batch32_20_epochs.csv) · [Selected configuration](../../configs/m2_best.yaml)

## Review notes (Yiğitalp, 16 Dec) — do not put on the poster

- **AdamW was not actually tested.** The `adamw` and `adamw_cosine` rows in `validation_screen.csv` are identical to `control` and `cosine` down to the last digit, because `train.weight_decay` stayed at its default 0.0, which makes AdamW equal to Adam. Do not claim "Adam beat AdamW". Re-run with e.g. `--set train.optimizer=adamw --set train.weight_decay=1e-4` if we want that comparison.
- **The SGD run failed** (1.95% top-1, below the 2.2% chance level for 45 classes). Treat it as a broken run, not as "SGD is bad".
- 93.44% is the validation number that was also used to pick the checkpoint, so it is slightly optimistic. The test-set number is in `results/results.csv` (row `hasan_m2_full_cosine_batch32_20epochs`, split `test`); use that one on the poster.
- Please don't force-add every run's `model.keras` (four 9.8 MB files went into git with this branch). Only the selected model is needed by the others.
