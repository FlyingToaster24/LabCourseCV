# M2 — Hyperparameter tuning and regularization

- We screened 15 initial settings and ran six short follow-ups. Each run used 2,048 training images and 1,024 validation images, with two classifier epochs and two fine-tuning epochs.
- In the constant learning-rate comparison, `0.0001` scored **74.71%**, the highest of the three rates tested. We used it as the peak fine-tuning rate for the cosine schedule.
- The selected MobileNetV2 used **Adam, cosine decay with one warm-up epoch, batch size 32, and 20 epochs**. It trained the classifier for five epochs and fine-tuned the full backbone for 15.
- The saved model reached **93.44% top-1 on 6,300 validation images**, up **2.56 percentage points** from the **90.89%** baseline. Its checkpoint came from epoch 18, when validation loss was lowest (**0.2816**).
- The full batch-size-64 run reached **93.38%**. Batch size 32 got four more images right on the shared validation set, so the two full runs were close.

![Top-1 validation accuracy at three constant fine-tuning learning rates](../../figures/m2/learning_rate.png)

*Learning-rate sensitivity on the 1,024-image validation subset. Adam, batch size 64, and the four-epoch training budget were fixed.*

[Short-run results](../../results/m2/validation_screen.csv) · [Full comparison](../../results/m2/full_batch32_20_epochs.csv) · [Selected configuration](../../runs/hasan_m2_full_cosine_batch32_20epochs/config.yaml)
