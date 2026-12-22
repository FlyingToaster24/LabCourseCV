"""Write an on-device benchmark result into results/results.csv (column latency_device_ms).

    python scripts/log_device_result.py result.json          # the text copied from deploy/web/benchmark/
    python scripts/log_device_result.py result.json --dry-run

The benchmark page gives one line of JSON per run. For every model in it, this copies the accuracy columns of the
newest test row in results.csv and appends a row with latency_device_ms filled in, as scripts/latency_batch.py does
for the PC. The raw result is kept in results/device_<device>_<date>.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.results import RESULTS_CSV, append_row  # noqa: E402

COPIED = ("exp_id", "owner", "method", "variant", "split", "top1", "top5", "macro_f1", "params", "size_mb",
          "size_gzip_mb", "config")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    ap.add_argument("--device", default=None, help="device name, if the one typed on the page is wrong or missing")
    ap.add_argument("--dry-run", action="store_true", help="only print the rows")
    a = ap.parse_args()

    res = json.loads(a.file.read_text(encoding="utf-8"))
    device = a.device or res["device"]
    if device == "unnamed device":
        raise SystemExit("The result has no device name. Pass one with --device.")
    with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
        newest = {(r["exp_id"], r["variant"]): r for r in csv.DictReader(f) if r["split"] == "test"}
    missing = [f"{m['exp_id']}:{m['variant']}" for m in res["results"] if (m["exp_id"], m["variant"]) not in newest]
    if missing:
        raise SystemExit(f"No test row in results.csv for {', '.join(missing)}")

    for m in res["results"]:
        src = newest[(m["exp_id"], m["variant"])]
        print(f"{m['exp_id']:>16} {m['variant']:>5}  {m['median_ms']:7.2f} ms  "
              f"{m['correct']}/{m['tiles']} correct, {m['same_as_pc']}/{m['tiles']} same as PC")
        if not a.dry_run:
            append_row({**{k: src[k] for k in COPIED}, "latency_device_ms": m["median_ms"],
                        "notes": f"on-device: {device} ({res['runtime']}, {res['warmup']} warm-up, median of {res['runs']}, "
                                 f"p90 {m['p90_ms']} ms, measured {res['date']}); demo tiles {m['correct']}/{m['tiles']} correct, "
                                 f"{m['same_as_pc']}/{m['tiles']} same as PC; accuracy copied from the {src['date']} row"})
    if not a.dry_run:
        tag = re.sub(r"[^a-z0-9]+", "-", device.lower()).strip("-")
        out = REPO / "results" / f"device_{tag}_{res['date']}.json"
        out.write_text(json.dumps({**res, "device": device}, indent=2), encoding="utf-8")
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
