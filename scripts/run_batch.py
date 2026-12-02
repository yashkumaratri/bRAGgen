#!/usr/bin/env python
"""Run bRAGgen (or an ablation / baseline config) over a CSV of questions.

Results are appended to <out>/results.jsonl one row at a time, so a killed job loses at
most the row in flight; re-running the same command resumes automatically.

Examples
  python scripts/run_batch.py --config configs/full.yaml --out runs/llama3_full
  python scripts/run_batch.py --config configs/full.yaml --config configs/models/qwen2.5-7b.yaml \
      --ids-file data/eval105_ids.txt --out runs/qwen_full
  python scripts/run_batch.py --config configs/ablation/zero_shot.yaml --out runs/zs \
      --set model.name=mistralai/Mistral-7B-Instruct-v0.2
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from braggen import __version__  # noqa: E402
from braggen.config import CacheConfig, load_config  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", action="append", default=[], help="YAML config (repeatable, merged in order)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL", help="config override")
    ap.add_argument("--csv", default="data/questions.csv")
    ap.add_argument("--question-col", default="question")
    ap.add_argument("--id-col", default=None, help="row id column (default: row index)")
    ap.add_argument("--pmid-col", default="pubid", help="source PMID column (excluded from retrieval)")
    ap.add_argument("--context-col", default=None,
                    help="use this column as static context (context-prompted baseline)")
    ap.add_argument("--ids-file", default=None, help="file with one row id per line to restrict to")
    ap.add_argument("--exclude-ids-file", default=None,
                    help="row ids to exclude (e.g. keep calibration disjoint from an eval sample)")
    ap.add_argument("--sample", type=int, default=0,
                    help="randomly sample N rows (reproducible with --sample-seed); 0 = all")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--summary-every", type=int, default=25)
    return ap.parse_args()


def setup_logging(out: str) -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    for h in (logging.FileHandler(os.path.join(out, "run.log"), encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        root.addHandler(h)
    for noisy in ("urllib3", "httpx", "sentence_transformers", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # Loading a SentenceTransformer resets the *root* level to WARNING; explicit levels on our
    # own loggers keep per-row INFO lines regardless of what libraries do to the root logger.
    for ours in ("braggen", "run_batch"):
        logging.getLogger(ours).setLevel(logging.INFO)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def done_ids(path: str) -> set:
    if not os.path.exists(path):
        return set()
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.add(str(json.loads(line)["id"]))
            except Exception:
                continue               # tolerate a truncated last line from a killed job
    return out


def write_summary(results_path: str, out_csv: str) -> None:
    rows = []
    with open(results_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            rows.append({
                "id": r["id"], "query": r["query"], "answer": r["answer"],
                "answer_words": len(r["answer"].split()),
                "safe_score": r["uncertainty"]["safe_score"],
                "confidence": r["uncertainty"].get("confidence"), "entropy": r["uncertainty"]["entropy"],
                "violations": r["constraints"]["violations"],
                "cache_hit": r["trace"]["cache_hit"], "external_retrieval": r["trace"]["external_retrieval"],
                "deferred": r["trace"]["deferred"], "n_docs": len(r["evidence"]["documents"]),
                "pmids": ";".join(d["pmid"] for d in r["evidence"]["documents"] if d["pmid"]),
                "tfams_mode": r["tfams"]["mode"], "tfams_stability": r["tfams"]["stability"],
                "tfams_stability_raw": r["tfams"].get("stability_raw"),
                "cache_admitted": bool(r["trace"].get("cache_admitted")),
                "latency_sec": r["timings"]["total"],
            })
    if not rows:
        return
    pd.DataFrame(rows).sort_values("id", key=lambda s: pd.to_numeric(s, errors="coerce")) \
        .to_csv(out_csv, index=False)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    setup_logging(args.out)
    log = logging.getLogger("run_batch")

    cfg = load_config(args.config, args.set)
    if cfg.cache.dir == CacheConfig().dir:          # keep each run's cache with the run
        cfg.cache.dir = os.path.join(args.out, "cache")
    with open(os.path.join(args.out, "config.yaml"), "w") as f:
        yaml.safe_dump({"version": __version__, "fingerprint": cfg.fingerprint(),
                        "args": vars(args), "config": cfg.to_dict()}, f, sort_keys=False)
    log.info("bRAGgen %s | config %s | out %s", __version__, cfg.fingerprint(), args.out)

    df = pd.read_csv(args.csv)
    df["_id"] = df[args.id_col].astype(str) if args.id_col else df.index.astype(str)
    if args.ids_file:
        with open(args.ids_file) as f:
            keep = {l.strip() for l in f if l.strip()}
        df = df[df["_id"].isin(keep)]
        log.info("Restricted to %d ids from %s", len(df), args.ids_file)
    if args.exclude_ids_file:
        with open(args.exclude_ids_file) as f:
            drop = {l.strip() for l in f if l.strip()}
        df = df[~df["_id"].isin(drop)]
        log.info("Excluded %d ids from %s; %d rows remain", len(drop), args.exclude_ids_file, len(df))
    if args.sample and args.sample < len(df):
        df = df.sample(n=args.sample, random_state=args.sample_seed)
        with open(os.path.join(args.out, "sampled_ids.txt"), "w") as f:
            f.write("\n".join(df["_id"]) + "\n")
        log.info("Randomly sampled %d rows (seed %d) -> sampled_ids.txt", len(df), args.sample_seed)
    end = len(df) if args.end < 0 else min(args.end, len(df))
    df = df.iloc[args.start:end]

    results_path = os.path.join(args.out, "results.jsonl")
    skip = set() if args.no_resume else done_ids(results_path)
    todo = df[~df["_id"].isin(skip)]
    log.info("%d rows selected, %d already done, %d to run", len(df), len(df) - len(todo), len(todo))
    if todo.empty:
        write_summary(results_path, os.path.join(args.out, "summary.csv"))
        return

    from braggen.pipeline import BRAGgen
    system = BRAGgen(cfg, anchor_log=os.path.join(args.out, "anchors.jsonl"))

    t_all = time.time()
    n_done = 0
    with open(results_path, "a", encoding="utf-8") as out_f, \
         open(os.path.join(args.out, "errors.jsonl"), "a", encoding="utf-8") as err_f:
        for _, row in todo.iterrows():
            rid = row["_id"]
            query = str(row[args.question_col])
            pmid = None
            if args.pmid_col in row and pd.notna(row[args.pmid_col]):
                pmid = str(row[args.pmid_col]).split(".")[0]
            static = str(row[args.context_col]) if args.context_col else None
            set_seed(cfg.seed + (int(rid) if rid.isdigit() else hash(rid) % 10_000))
            try:
                res = system.answer(query, source_pmid=pmid, static_context=static)
            except Exception as e:
                log.exception("Row %s failed", rid)
                err_f.write(json.dumps({"id": rid, "query": query, "error": repr(e),
                                        "traceback": traceback.format_exc()}) + "\n")
                err_f.flush()
                if isinstance(e, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                continue
            res = {"id": rid, "source_pmid": pmid, **res}
            out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
            out_f.flush()
            n_done += 1
            log.info("Row %s | %.1fs | safe=%.4f conf=%.2f | viol=%d | docs=%d | tfams=%s",
                     rid, res["timings"]["total"], res["uncertainty"]["safe_score"],
                     res["uncertainty"]["confidence"],
                     res["constraints"]["violations"], len(res["evidence"]["documents"]),
                     res["tfams"]["mode"])
            if n_done % args.summary_every == 0:
                write_summary(results_path, os.path.join(args.out, "summary.csv"))
    write_summary(results_path, os.path.join(args.out, "summary.csv"))
    log.info("Finished %d rows in %.1f min", n_done, (time.time() - t_all) / 60)


if __name__ == "__main__":
    main()
