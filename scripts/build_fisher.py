#!/usr/bin/env python
"""Build TFAMS Fisher snapshots and stability statistics (offline calibration).

The supplement's three implicit temporal anchors map to three snapshot builders:

  pubmed        retrieved PubMed evidence, bucketed by publication period (evolving consensus)
  interactions  expert-validated / high-confidence interaction traces (anchors.jsonl from runs)
  corpus        a reference corpus standing in for the frozen pretrained prior (e.g. guideline
                or textbook text files), stamped with a single checkpoint time

then ``stats`` combines all snapshots into S_j = mu_j / (sigma_j^2 + eps) and its rank
percentile, written to ``tfams.stability_path``.

Examples
  python scripts/build_fisher.py pubmed --config configs/full.yaml --csv data/questions.csv \
      --n-queries 200 --buckets 4 --out runs/fisher
  python scripts/build_fisher.py interactions --config configs/full.yaml \
      --anchors runs/llama3_full/anchors.jsonl --buckets 2 --out runs/fisher
  python scripts/build_fisher.py corpus --config configs/full.yaml --files ref/*.txt \
      --time 2019-01-01 --out runs/fisher
  python scripts/build_fisher.py stats --snapshots runs/fisher --out runs/fisher/stability.pt
"""
from __future__ import annotations

import argparse
import glob
import logging
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from braggen.config import load_config  # noqa: E402

log = logging.getLogger("build_fisher")


def _lm(cfg):
    from braggen.model import LanguageModel
    return LanguageModel(cfg.model)


def _save(lm, cfg, examples, time_k, anchor, out, meta):
    from braggen.tfams import FisherSnapshot, estimate_fisher
    log.info("Fisher snapshot %s @ %s on %d examples", anchor, time_k, len(examples))
    F = estimate_fisher(lm, examples, cfg.tfams.param_pattern)
    snap = FisherSnapshot(time_k, anchor, len(examples), F,
                          {**meta, "model": cfg.model.name, "adapter": cfg.model.adapter,
                           "param_pattern": cfg.tfams.param_pattern})
    path = os.path.join(out, f"snapshot_{anchor}_{time_k.replace(':', '')}.pt")
    snap.save(path)
    log.info("wrote %s", path)


def cmd_pubmed(args, cfg):
    import pandas as pd
    from braggen.retrieval.pubmed import PubMedRetriever
    from braggen.tfams import bucket_by_time

    cfg.retrieval.years_back = args.years_back
    cfg.retrieval.max_docs = args.docs_per_query
    ret = PubMedRetriever(cfg.retrieval)
    qs = pd.read_csv(args.csv)[args.question_col].dropna().astype(str).tolist()
    random.Random(args.seed).shuffle(qs)
    seen, recs = set(), []
    for q in qs[: args.n_queries]:
        for d in ret.search(q):
            if d.pmid in seen or not d.date:
                continue
            seen.add(d.pmid)
            recs.append({"date": d.date, "text": d.text, "pmid": d.pmid})
    log.info("Collected %d dated abstracts", len(recs))
    lm = _lm(cfg)
    for t_k, grp in bucket_by_time(recs, "date", args.buckets):
        _save(lm, cfg, [(r["text"], None) for r in grp], t_k, "pubmed", args.out,
              {"pmids": [r["pmid"] for r in grp], "date_range": [grp[0]["date"], grp[-1]["date"]]})


def cmd_interactions(args, cfg):
    from braggen.prompts import build_user_message
    from braggen.tfams import AnchorLog, bucket_by_time

    recs = []
    for p in args.anchors:
        recs += AnchorLog.read(p)
    log.info("Loaded %d anchor interactions", len(recs))
    lm = _lm(cfg)
    for t_k, grp in bucket_by_time(recs, "time", args.buckets):
        ex = [(lm.format_chat(cfg.prompt.system, build_user_message(r["query"], r.get("context", ""),
                                                                      cfg.prompt)), r["answer"])
              for r in grp]
        _save(lm, cfg, ex, t_k, "interactions", args.out, {"n": len(grp)})


def cmd_corpus(args, cfg):
    files = [f for pat in args.files for f in glob.glob(pat)]
    chunks = []
    for fp in files:
        with open(fp, encoding="utf-8", errors="ignore") as f:
            words = f.read().split()
        chunks += [" ".join(words[i: i + args.chunk_words]) for i in range(0, len(words), args.chunk_words)]
    random.Random(args.seed).shuffle(chunks)
    chunks = chunks[: args.max_chunks]
    log.info("Corpus prior: %d chunks from %d files", len(chunks), len(files))
    lm = _lm(cfg)
    _save(lm, cfg, [(c, None) for c in chunks], args.time, "prior", args.out, {"files": files})


def cmd_stats(args, cfg):
    from braggen.tfams import FisherSnapshot, StabilityStats
    paths = sorted(glob.glob(os.path.join(args.snapshots, "snapshot_*.pt")))
    if not paths:
        raise SystemExit(f"No snapshots in {args.snapshots}")
    snaps = sorted((FisherSnapshot.load(p) for p in paths), key=lambda s: s.time)
    for s in snaps:
        log.info("snapshot %s %s n=%d", s.time, s.anchor, s.n_examples)
    stats = StabilityStats.from_snapshots(snaps, cfg.tfams.eps)
    out = args.out or cfg.tfams.stability_path
    stats.save(out)
    log.info("wrote %s  meta=%s", out, stats.meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--config", action="append", default=[])
        p.add_argument("--set", action="append", default=[])
        p.add_argument("--out", required=True)
        p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("pubmed"); common(p)
    p.add_argument("--csv", default="data/questions.csv")
    p.add_argument("--question-col", default="question")
    p.add_argument("--n-queries", type=int, default=200)
    p.add_argument("--docs-per-query", type=int, default=5)
    p.add_argument("--years-back", type=int, default=25)
    p.add_argument("--buckets", type=int, default=4)

    p = sub.add_parser("interactions"); common(p)
    p.add_argument("--anchors", nargs="+", required=True)
    p.add_argument("--buckets", type=int, default=2)

    p = sub.add_parser("corpus"); common(p)
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--time", required=True, help="checkpoint date, e.g. 2019-01-01")
    p.add_argument("--chunk-words", type=int, default=300)
    p.add_argument("--max-chunks", type=int, default=400)

    p = sub.add_parser("stats"); common(p)
    p.add_argument("--snapshots", required=True)

    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    if args.cmd != "stats":
        os.makedirs(args.out, exist_ok=True)
    cfg = load_config(args.config, args.set)
    {"pubmed": cmd_pubmed, "interactions": cmd_interactions, "corpus": cmd_corpus,
     "stats": cmd_stats}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
