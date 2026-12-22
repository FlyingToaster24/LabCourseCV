# Demo video

`demo_video.mp4`: 1920 x 1080, 30 fps, no sound, under the course limit of 120 s.

| Part | Shows |
| --- | --- |
| Opening | The question, model, dataset, team |
| Single images | Eight test images dragged into `deploy/web/demo.html`, one of them classified wrongly |
| All 45 images | One unseen test image per class: 40 right, 5 wrong |
| How we got to this model | Baseline, M2, M1, M3 and M4 with accuracy, size and latency |
| Result | Accuracy, size, desktop CPU latency, and where the model still fails |

The demo is a recording of the real page running the real model (`qat_final`, INT8) in the browser. No prediction is
typed in by hand; only the mouse movement is scripted. The slide numbers come from `results/results.csv`.

## Change it

Edit the slides in `source/slides.html` (for example when the device latency is known) or the image list at the top of
`source/record.js`, then run from the repo root (needs Node with `playwright`, and `ffmpeg`):

```
node deliverables/video/source/record.js
```

## Show it live

`python deploy/web/serve.py`, then open `http://localhost:8000/demo.html`. Any image file can be dropped in.
