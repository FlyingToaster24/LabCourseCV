"""Everything that is still open, in one resumable command (written 17 Dec for the GPU desktop).

    python scripts/run_remaining.py                    # the whole chain, skips every step that is already done
    python scripts/run_remaining.py --dry-run          # only print the plan and what is done
    python scripts/run_remaining.py --from robustness  # start at a later stage (earlier results must exist)
    python scripts/run_remaining.py --smoke            # tiny pipeline check (1 epoch on 256 images); use a scratch copy

Stages (each writes the usual run folders and results.csv rows):
    m1          M1 augmentation sweep: m1_geometric, m1_geo_photo, m1_geo_photo_mixup (baseline recipe + augmentation)
    final       final_v1 = M2 best recipe + the best M1 variant (by validation accuracy); evaluate, export, test
    prune       prune_final_s50 = 50 % standard pruning of the final model (the best M4 setting)
    qat         quantization-aware training: qat_baseline_v1, qat_final, qat_prune_final_s50 (zeros kept)
    robustness  robustness suite for the M1 variants and all deployment candidates
    latency     every TFLite file timed on THIS machine in one session (CPU, 1 thread), old models included
    figures     comparison table and figures, training curves, failure cases, deliverables/ refreshed

Rules that decide things automatically (all printed and written to logs/run_remaining.log):
    - best M1 = highest validation top-1 among the three variants
    - the "final model" is final_v1 only if its validation top-1 beats M2 (hasan_m2_full_cosine_batch32_20epochs);
      otherwise the M2 model is used for pruning and QAT (plan: "combined model worse than best single method")

Needs a GPU for the training stages (it stops if TensorFlow sees none; --allow-cpu overrides). Every step is a
separate process, so a crash or a closed laptop lid loses at most the step that was running: run it again.
Afterwards: git add results figures deliverables docs && git commit && git push (see the summary it prints).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
LOG = REPO / "logs" / "run_remaining.log"
PY = sys.executable

M1 = ["m1_geometric", "m1_geo_photo", "m1_geo_photo_mixup"]
M2 = "hasan_m2_full_cosine_batch32_20epochs"
FINAL_NEW = "final_v1"
PRUNE = "prune_final_s50"
STAGES = ["m1", "final", "prune", "qat", "robustness", "latency", "figures"]
PTQ = ["fp32", "fp16", "dynamic", "int8"]

SMOKE_DATA = ["data.limit_train=256", "data.limit_val=128"]
SMOKE_TRAIN = SMOKE_DATA + ["train.head_epochs=1", "train.epochs=1", "model.weights=null"]  # no ImageNet download
SMOKE_PRUNE = SMOKE_DATA + ["data.batch_size=32", "prune.epochs=2", "prune.frequency=2"]
SMOKE_QAT = SMOKE_DATA + ["qat.batch_size=32", "qat.epochs=1"]


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(*args: str) -> None:
    cmd = [PY, *args]
    log("$ " + " ".join(a if " " not in a else f'"{a}"' for a in args))
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=REPO, check=True)
    log(f"  done in {(time.perf_counter() - t0) / 60:.1f} min")


def sets(items: list[str]) -> list[str]:
    out = []
    for i in items:
        out += ["--set", i]
    return out


def exists(*parts: str) -> bool:
    return (RUNS.joinpath(*parts)).exists()


def val_top1(exp_id: str) -> float | None:
    """Validation top-1 of a run: eval/keras_val.json, else the best epoch in train_summary.json."""
    p = RUNS / exp_id / "eval" / "keras_val.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["top1"]
    p = RUNS / exp_id / "train_summary.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8")).get("best_val_accuracy")
    return None


def evaluate(exp_id: str, split: str, variant: str = "keras", notes: str = "") -> None:
    if exists(exp_id, "eval", f"{variant}_{split}.json"):
        return
    args = ["-m", "src.evaluate", exp_id, "--split", split, "--variant", variant]
    if variant != "keras":
        args.append("--no-latency")  # latency only in the latency stage, one machine, one session
    if notes:
        args += ["--notes", notes]
    run(*args)


def export(exp_id: str, variants: list[str]) -> None:
    missing = [v for v in variants if not exists(exp_id, f"model_{v}.tflite")]
    if missing:
        run("-m", "src.export_tflite", exp_id, "--variants", *missing)


# ------------------------------------------------------------------ stages

def stage_m1(a) -> None:
    for name in M1:
        if not exists(name, "model.keras"):
            if exists(name):
                shutil.rmtree(RUNS / name)  # unfinished run from an interrupted attempt
            run("-m", "src.train", f"configs/{name}.yaml", *sets(SMOKE_TRAIN if a.smoke else []))
        evaluate(name, "val", notes="M1 augmentation variant")
    for name in M1:
        log(f"  {name:>22}: val top-1 {val_top1(name):.4f}")


def best_m1() -> str:
    scores = {n: val_top1(n) for n in M1 if val_top1(n) is not None}
    if not scores:
        raise SystemExit("No M1 results yet: run the m1 stage first")
    best = max(scores, key=scores.get)
    log(f"Best M1 variant: {best} ({scores[best]:.4f} val)")
    return best


def stage_final(a) -> None:
    import yaml
    best = best_m1()
    evaluate(best, "test", notes="best M1 variant, test set")
    d = yaml.safe_load((REPO / "configs" / f"{best}.yaml").read_text(encoding="utf-8"))["data"]
    if not exists(FINAL_NEW, "model.keras"):
        if exists(FINAL_NEW):
            shutil.rmtree(RUNS / FINAL_NEW)
        run("-m", "src.train", "configs/final_v1.yaml",
            *sets([f"data.augment={d['augment']}", f"data.mix={d.get('mix', 'none')}",
                   f"data.mix_alpha={d.get('mix_alpha', 0.2)}", f"notes=M2 best recipe + {best} augmentation"]
                  + (SMOKE_TRAIN if a.smoke else [])))
    evaluate(FINAL_NEW, "val", notes=f"combined final model (M2 recipe + {best})")
    evaluate(FINAL_NEW, "test", notes=f"combined final model (M2 recipe + {best}), test set")
    export(FINAL_NEW, PTQ)
    for v in PTQ:
        evaluate(FINAL_NEW, "test", v, notes="M3 PTQ of the combined final model")


def final_model() -> str:
    new, old = val_top1(FINAL_NEW), val_top1(M2)
    if new is None:
        raise SystemExit("final_v1 does not exist yet: run the final stage first")
    choice = FINAL_NEW if old is None or new >= old else M2
    log(f"Final model: {choice} (final_v1 val {new:.4f} vs M2 val {old if old is None else round(old, 4)})")
    return choice


def stage_prune(a) -> None:
    final = final_model()
    if not exists(PRUNE, "model.keras"):
        if exists(PRUNE):
            shutil.rmtree(RUNS / PRUNE)
        run("-m", "src.prune", "configs/prune.yaml",
            *sets([f"prune.base_run={final}", "prune.policy=standard", "prune.sparsity=0.5", f"exp_id={PRUNE}",
                   "owner=alp", f"notes=Standard pruning 50 % of the final model {final}"]
                  + (SMOKE_PRUNE if a.smoke else [])))
    evaluate(PRUNE, "val", notes=f"pruned final model ({final}, 50 %)")
    evaluate(PRUNE, "test", notes=f"pruned final model ({final}, 50 %), test set")
    export(PRUNE, ["fp32", "int8"])
    for v in ["fp32", "int8"]:
        evaluate(PRUNE, "test", v, notes=f"pruned final model ({final}, 50 %), test set")


def stage_qat(a) -> None:
    final = final_model()
    for exp_id, base, keep_zeros in [("qat_baseline_v1", "baseline_v1", False), ("qat_final", final, False),
                                     ("qat_prune_final_s50", PRUNE, True)]:
        if not exists(base, "model.keras"):
            log(f"  skip {exp_id}: {base} has no model.keras")
            continue
        if not exists(exp_id, "model_int8.tflite"):
            if exists(exp_id):
                shutil.rmtree(RUNS / exp_id)
            run("-m", "src.qat", "configs/qat.yaml",
                *sets([f"qat.base_run={base}", f"exp_id={exp_id}", f"qat.preserve_sparsity={str(keep_zeros).lower()}",
                       f"notes=QAT of {base}"] + (SMOKE_QAT if a.smoke else [])))
        for s in ["val", "test"]:
            evaluate(exp_id, s, "int8", notes=f"QAT of {base}")


def stage_robustness(a) -> None:
    final = final_model()
    specs = [f"{n}:keras" for n in M1 if exists(n, "model.keras")]
    specs += [f"{final}:fp32", f"{final}:int8", f"{PRUNE}:int8"]
    specs += [f"{e}:int8" for e in ["qat_baseline_v1", "qat_final", "qat_prune_final_s50"] if exists(e, "model_int8.tflite")]
    if final != FINAL_NEW and exists(FINAL_NEW, "model_int8.tflite"):
        specs.append(f"{FINAL_NEW}:int8")
    todo = [s for s in dict.fromkeys(specs) if not (REPO / "results" / "robustness" / f"{s.replace(':', '_')}.csv").exists()]
    for s in todo:  # one model per call: every model gets its own results row, and a crash loses only one model
        run("-m", "src.robustness", s, *(["--per-class", "5"] if a.smoke else []),
            *(["--ucmerced", a.ucmerced] if a.ucmerced else []))
    if not todo:
        log("  robustness: everything measured already")


def stage_latency(a) -> None:
    final = final_model()
    for exp_id in ["baseline_v1", M2]:
        export(exp_id, PTQ)  # the old models' FP16/dynamic files are not in git
    export(final, PTQ)
    runs = ["baseline_v1", M2, "prune_std_s50", final, PRUNE, "qat_baseline_v1", "qat_final", "qat_prune_final_s50"]
    runs = [r for r in dict.fromkeys(runs) if exists(r)]
    run("scripts/latency_batch.py", *runs, "--variants", *PTQ, "--repeats", "1" if a.smoke else "7",
        "--machine", a.machine)


def stage_figures(a) -> None:
    final = final_model()
    run("-m", "src.plot_compare", "--machine", a.machine)
    for exp_id in dict.fromkeys([FINAL_NEW, final, *M1]):
        if exists(exp_id, "history.csv"):
            run("-m", "src.plots", exp_id)
    run("-m", "src.plots", final, "--variant", "int8", "--split", "test")
    label = "Final model" if final == FINAL_NEW else "M2 tuned"
    run("-m", "src.failure_cases", final, "--variant", "int8", "--name", label)
    if exists("qat_final", "model_int8.tflite"):  # the recommended model: its mistakes go on the poster
        run("-m", "src.plots", "qat_final", "--variant", "int8", "--split", "test")
        run("-m", "src.failure_cases", "qat_final", "--variant", "int8", "--name", "Final model, INT8 QAT")
    run("scripts/make_web_demo.py", final, "--name", f"{label}, full INT8")
    refresh_deliverables(final)


def refresh_deliverables(final: str) -> None:
    d = REPO / "deliverables"
    failures = "qat_final" if (REPO / "figures/qat_final/failure_cases_int8_test.png").exists() else final
    copies = {
        "figures/comparison/accuracy_vs_latency.png": "figures/09_accuracy_vs_latency_all_models.png",
        "figures/comparison/quantization.png": "figures/06_m3_quantization_variants_test.png",
        "figures/comparison/robustness.png": "figures/08_robustness_accuracy_per_corruption.png",
        "figures/comparison/robustness_m1.png": "figures/13_m1_augmentation_robustness.png",
        "figures/comparison/m1_augmentation.png": "figures/14_m1_augmentation_val.png",
        f"figures/{final}/curves.png": "figures/15_final_model_training_curves.png",
        f"figures/{failures}/failure_cases_int8_test.png": "figures/10_failure_cases_final_int8_test.png",
        f"figures/{failures}/confusion_int8_test.png": "figures/11_final_int8_confusion_test.png",
        f"figures/{failures}/top_confusions_int8_test.png": "figures/12_final_int8_top_confusions_test.png",
        "figures/comparison/comparison_test.csv": "tables/comparison_test.csv",
        "results/results.csv": f"tables/results_snapshot_{time.strftime('%Y-%m-%d')}.csv",
        f"runs/{final}/model_int8.tflite": "models/final_int8.tflite",
        f"runs/{final}/model_fp32.tflite": "models/final_fp32.tflite",
        f"runs/{PRUNE}/model_int8.tflite": "models/final_pruned50_int8.tflite",
        "runs/qat_final/model_int8.tflite": "models/final_qat_int8.tflite",
    }
    for src, dst in copies.items():
        s = REPO / src
        if s.exists():
            (d / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d / dst)
    log("  deliverables/ refreshed (old figures with the same number were replaced)")


# ------------------------------------------------------------------ main

def status() -> None:
    final = None
    try:
        final = final_model() if val_top1(FINAL_NEW) is not None else None
    except SystemExit:
        pass
    rows = [(n, exists(n, "model.keras"), val_top1(n)) for n in M1 + [FINAL_NEW, PRUNE]]
    rows += [(n, exists(n, "model_int8.tflite"), None) for n in ["qat_baseline_v1", "qat_final", "qat_prune_final_s50"]]
    print("Run                     done   val top-1")
    for n, done, acc in rows:
        print(f"  {n:<22} {'yes' if done else ' - ':>4}   {'' if acc is None else f'{acc:.4f}'}")
    print(f"Final model so far: {final or '(decided after the final stage)'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=STAGES, default=STAGES[0], help="first stage to run")
    ap.add_argument("--to", dest="stop", choices=STAGES, default=STAGES[-1], help="last stage to run")
    ap.add_argument("--machine", default=f"{platform.node()} (GPU desktop CPU)",
                    help="name for the latency rows (default: this computer's name)")
    ap.add_argument("--ucmerced", default=None, help="UC Merced Images folder, adds the real domain-shift test")
    ap.add_argument("--allow-cpu", action="store_true", help="train even if TensorFlow sees no GPU (very slow)")
    ap.add_argument("--smoke", action="store_true", help="pipeline check with tiny data; run it in a scratch copy")
    ap.add_argument("--dry-run", action="store_true", help="only show what is done and what would run")
    a = ap.parse_args()

    stages = STAGES[STAGES.index(a.start): STAGES.index(a.stop) + 1]
    if a.dry_run:
        status()
        print("Would run stages:", ", ".join(stages))
        return
    if not os.environ.get("NWPU_ROOT") and not (REPO / "NWPU-RESISC45" / "airplane").exists():
        raise SystemExit("Dataset not found: set NWPU_ROOT to the NWPU-RESISC45 folder (see docs/TRAINING_ON_GPU_DESKTOP.md)")
    if any(s in stages for s in ("m1", "final", "prune", "qat")) and not (a.allow_cpu or a.smoke):
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            raise SystemExit("TensorFlow sees no GPU. On Windows TensorFlow only uses the GPU inside WSL2: "
                             "see docs/TRAINING_ON_GPU_DESKTOP.md (or pass --allow-cpu).")
        log(f"GPU: {[g.name for g in gpus]}")

    log(f"=== run_remaining: stages {stages}{' (SMOKE TEST)' if a.smoke else ''} on {platform.node()}")
    t0 = time.perf_counter()
    for s in stages:
        log(f"--- stage {s}")
        globals()[f"stage_{s}"](a)
    log(f"=== all done in {(time.perf_counter() - t0) / 3600:.1f} h")
    status()
    print("""
Next: check figures/comparison/ and deliverables/, then share the results:
    git pull
    git add results figures deliverables docs
    git add -f runs/final_v1/model_int8.tflite runs/prune_final_s50/model_int8.tflite runs/qat_final/model_int8.tflite
    git commit -m "Final pipeline: M1 sweep, final model, pruning, QAT, robustness, latency"
    git push""")


if __name__ == "__main__":
    main()
