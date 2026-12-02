#!/usr/bin/env python
"""Build calibration.json from one or more uncalibrated runs' results.jsonl.

  python scripts/make_calibration.py runs/calib_s80/results.jsonl --out runs/calib/calibration.json

The calibration run should use the same model, adapter, embedder and TFAMS stability file as
the evaluation run, on questions disjoint from the evaluation sample
(run_batch.py --exclude-ids-file). For per-mode safe-score distributions the run must have
realistic TFAMS modes, i.e. be run with a TFAMS-only calibration (see slurm/calibrate.sbatch).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from braggen.calibration import Calibration  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for p in args.results:
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(l) for l in f if l.strip()]
    cal = Calibration.from_results(rows, {"sources": args.results})
    cal.save(args.out)
    if not any(k.startswith("safe_score|stable") for k in cal.dists):
        print("note: no stable-mode rows; stable queries will use the pooled safe-score distribution")
    for k, d in cal.dists.items():
        q = lambda p: d[min(len(d) - 1, int(p * len(d)))]
        print(f"{k:22s} n={len(d):4d}  p10={q(.1):.4f}  p50={q(.5):.4f}  p90={q(.9):.4f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
