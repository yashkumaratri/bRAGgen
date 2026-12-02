"""End-to-end bRAGgen inference (Supplementary Methods, "End-to-End Inference Pipeline").

  1 cache lookup -> 2 evidence retrieval -> 3 graph fusion -> 4 TFAMS modulation ->
  5 MC-dropout generation (S samples, NLL, entropy, safe score) -> 6 constraint reranking ->
  7 sanitisation -> 8 logging / temporal checkpointing (cache admission + anchor log).

TFAMS's stability signal depends only on the query, so it is computed first; this lets
"volatile" queries force external retrieval and widen the context budget, and "stable"
queries lower the temperature and tighten constraints before sampling.

Every module can be switched off through the config, which is how the Table 4 ablations
(and the zero-shot / context-prompted baselines) are produced.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from .cache import SemanticCache
from .calibration import Calibration
from .config import Config
from .constraints import ConstraintReranker, parse_patient_profile
from .embedder import Embedder
from .fusion import FusionResult, GraphFusion, concat_documents
from .model import LanguageModel
from .postprocess import sanitize
from .prompts import build_user_message
from .retrieval import Document, PubMedRetriever, WebRetriever
from .retrieval.base import extract_keywords
from .tfams import TFAMS, AnchorLog, Modulation
from .uncertainty import uncertainty_metrics

logger = logging.getLogger(__name__)


class BRAGgen:
    def __init__(self, cfg: Config, lm: Optional[LanguageModel] = None,
                 embedder=None, anchor_log: Optional[str] = None,
                 pubmed=None, web=None):
        self.cfg = cfg
        self.lm = lm or LanguageModel(cfg.model)
        needs_embedder = cfg.cache.enabled or cfg.fusion.enabled
        self.embedder = embedder or (Embedder(cfg.embedder) if needs_embedder else None)
        self.cache = SemanticCache(cfg.cache, self.embedder) if cfg.cache.enabled else None
        self.fusion = GraphFusion(cfg.fusion, self.embedder) if self.embedder is not None else None
        r = cfg.retrieval
        self.pubmed = pubmed if pubmed is not None else (
            PubMedRetriever(r) if r.enabled and r.pubmed else None)
        self.web = web if web is not None else (WebRetriever(r) if r.enabled and r.web else None)
        self.reranker = ConstraintReranker(cfg.constraints.lambda_penalty, cfg.constraints.strict)
        self.calibration = Calibration.load(cfg.calibration_path)
        self.tfams = TFAMS(cfg.tfams, self.lm, self.calibration) if cfg.tfams.enabled else None
        self.anchors = AnchorLog(anchor_log) if (anchor_log and cfg.tfams.log_anchors) else None

    # ------------------------------------------------------------------ retrieval
    def _external(self, query: str, source_pmid: Optional[str]) -> List[Document]:
        docs: List[Document] = []
        excl = [source_pmid] if (source_pmid and self.cfg.retrieval.exclude_source_pmid) else []
        if self.pubmed is not None:
            try:
                docs += self.pubmed.search(query, exclude_pmids=excl)
            except Exception:
                logger.exception("PubMed retrieval failed")
        if self.web is not None:
            try:
                docs += self.web.search(query)
            except Exception:
                logger.exception("Web retrieval failed")
        return docs

    def _with_external(self, docs: List[Document], query: str,
                       source_pmid: Optional[str]) -> List[Document]:
        """Add external evidence. A cached copy of an article that was retrieved again is
        dropped so the fresh PubMed record (and its source relations) is used."""
        ext = self._external(query, source_pmid)
        fresh = {d.pmid for d in ext if d.pmid}
        return [d for d in docs if not (d.pmid and d.pmid in fresh)] + ext

    def _cache_documents(self, hit) -> List[Document]:
        """Expand a cache entry into the evidence documents it was built from.

        Entries store the selected documents individually (``meta["docs"]``). Older entries
        hold only the joined context, which is split on the fusion separator. Treating the
        joined context as one document lost most of it: fusion truncates every document to
        ``fusion.doc_chars``, so only the first cached abstract reached the prompt.
        """
        e = hit.entry
        meta = e.meta or {}
        recs = meta.get("docs")
        if not recs:
            parts = [t for t in e.document.split(self.cfg.fusion.separator) if t.strip()]
            pmids = meta.get("pmids") or []
            recs = [{"text": t, "pmid": pmids[i] if len(pmids) == len(parts) else ""}
                    for i, t in enumerate(parts)]
        base = {"cache_id": hit.entry_id, "similarity": hit.similarity, "cached_query": e.query}
        out = []
        for r in recs:
            title = r.get("title", "")
            out.append(Document(text=r["text"], source="cache", title=title, pmid=r.get("pmid", ""),
                                date=r.get("date", ""), url=r.get("url", ""),
                                keywords=extract_keywords(f"{title} {r['text']}".strip()),
                                meta={**base, "origin": r.get("source", ""),
                                      "journal": r.get("journal", "")}))
        return out

    def _cache_record(self, fused: FusionResult) -> Dict[str, Any]:
        n = self.cfg.fusion.doc_chars * 2          # what fusion embeds
        return {"pmids": [d.pmid for d in fused.selected if d.pmid],
                "docs": [{"text": d.text[:n], "title": d.title, "pmid": d.pmid, "date": d.date,
                          "url": d.url, "journal": d.meta.get("journal", ""),
                          "source": d.meta.get("origin") or d.source}
                         for d in fused.selected]}

    def _fuse(self, docs: List[Document]) -> FusionResult:
        if not docs:
            return FusionResult("", [], [], [], {"msg": "no_docs"})
        if self.cfg.fusion.enabled and self.fusion is not None:
            return self.fusion.fuse(docs)
        return concat_documents(self.cfg.fusion, docs)

    # ------------------------------------------------------------------ generation
    def _generate(self, query: str, context: str, mod: Modulation, timings: Dict) -> Dict[str, Any]:
        """Sample, score and compute uncertainty. ``confidence`` is the safe score's percentile
        among calibration queries sampled under the same TFAMS mode (the mode sets the sampling
        temperature, which shifts the safe-score distribution), or the raw safe score when
        uncalibrated."""
        g, u = self.cfg.generation, self.cfg.uncertainty
        ctx_chars = int(self.cfg.prompt.max_context_chars * mod.context_scale)
        user = build_user_message(query, context, self.cfg.prompt, ctx_chars)
        prompt = self.lm.format_chat(self.cfg.prompt.system, user)
        t0 = time.time()
        temp = g.temperature * mod.temperature_scale
        ids = self.lm.sample(prompt, g.num_samples, g, temp)
        timings["generate"] = timings.get("generate", 0.0) + time.time() - t0
        t0 = time.time()
        nlls = self.lm.sequence_nll(prompt, ids, u.nll_reduction, g.nll_under_dropout, g.mc_dropout_p)
        timings["score"] = timings.get("score", 0.0) + time.time() - t0
        samples = [self.lm.decode(x) for x in ids]
        um = uncertainty_metrics(nlls, u.temperature)
        cal = self.calibration
        um["confidence"] = (cal.percentile("safe_score", um["safe_score"], group=mod.mode)
                            if cal is not None and cal.has("safe_score") else um["safe_score"])
        um["confidence_ref"] = cal.reference("safe_score", mod.mode) if cal is not None else None
        return {"prompt": prompt, "samples": samples, "nlls": nlls, "temperature": temp,
                "sample_tokens": [len(x) for x in ids], **um}

    # ------------------------------------------------------------------ main entry
    def answer(self, query: str, source_pmid: Optional[str] = None,
               static_context: Optional[str] = None) -> Dict[str, Any]:
        """Answer one query. ``static_context`` bypasses cache/retrieval/fusion (used for the
        context-prompted baseline). ``source_pmid`` is excluded from retrieval."""
        cfg = self.cfg
        t_start = time.time()
        timings: Dict[str, float] = {}
        trace: Dict[str, Any] = {"cache_hit": False, "external_retrieval": False, "deferred": False}

        # 4 (computed first; query-only) TFAMS stability modulation
        mod = Modulation(None, "off")
        if self.tfams is not None:
            t0 = time.time()
            mod = self.tfams.modulate(query)
            timings["tfams"] = time.time() - t0

        docs: List[Document] = []
        if static_context is not None:
            fused = FusionResult(static_context, [], [], [], {"msg": "static_context"})
        else:
            # 1 cache lookup
            if self.cache is not None:
                t0 = time.time()
                hits = self.cache.lookup(query)
                for h in hits:
                    docs += self._cache_documents(h)
                trace["cache_hit"] = bool(hits)
                trace["cache_similarity"] = [h.similarity for h in hits]
                trace["cache_matched_query"] = [h.entry.query for h in hits]
                timings["cache"] = time.time() - t0
            # 2 external retrieval when cache is insufficient (or TFAMS says volatile)
            if cfg.retrieval.enabled and (not docs or mod.force_retrieval):
                t0 = time.time()
                docs = self._with_external(docs, query, source_pmid)
                trace["external_retrieval"] = True
                timings["retrieval"] = time.time() - t0
            # 3 graph fusion
            t0 = time.time()
            fused = self._fuse(docs)
            timings["fusion"] = time.time() - t0

        # 5 uncertainty-aware generation
        gen = self._generate(query, fused.context, mod, timings)

        # defer to retrieval when confidence is insufficient (cache-only context)
        if (static_context is None and cfg.uncertainty.defer_to_retrieval and cfg.retrieval.enabled
                and not trace["external_retrieval"] and gen["confidence"] < cfg.uncertainty.safe_threshold):
            t0 = time.time()
            docs = self._with_external(docs, query, source_pmid)
            trace["external_retrieval"] = True
            trace["deferred"] = True
            timings["retrieval"] = timings.get("retrieval", 0.0) + time.time() - t0
            fused = self._fuse(docs)
            trace["pre_deferral"] = {"safe_score": gen["safe_score"], "confidence": gen["confidence"],
                                     "entropy": gen["entropy"]}
            gen = self._generate(query, fused.context, mod, timings)

        # 6 constraint-aware reranking
        profile = parse_patient_profile(query)
        lam = cfg.constraints.lambda_penalty * mod.lambda_scale
        strict = mod.strict if mod.strict is not None else cfg.constraints.strict
        cands = self.reranker.rerank(gen["samples"], gen["nlls"], profile, lam, strict,
                                     enabled=cfg.constraints.enabled)
        best = cands[0]

        # 7 sanitisation
        answer = sanitize(best.text, query, cfg.prompt.max_words)
        result: Dict[str, Any] = {
            "query": query,
            "answer": answer,
            "raw_answer": best.text,
            "uncertainty": {"entropy": gen["entropy"], "safe_score": gen["safe_score"],
                            "confidence": gen["confidence"],
                            "calibrated": self.calibration is not None,
                            "confidence_ref": gen["confidence_ref"],
                            "nlls": gen["nlls"], "probs": gen["probs"],
                            "temperature": gen["temperature"]},
            "constraints": {"profile": profile.as_dict(), "lambda": lam, "strict": strict,
                            "violations": best.violations, "details": best.details,
                            "candidates": [{"score": c.score, "nll": c.nll, "violations": c.violations,
                                            "details": c.details} for c in cands]},
            "samples": gen["samples"],
            "evidence": {"documents": [d.brief() for d in fused.selected],
                         "scores": fused.selected_scores, "fusion": fused.debug,
                         "context": fused.context},
            "tfams": mod.as_dict(),
            "trace": trace,
        }

        # 8 logging & temporal checkpointing
        ok = best.violations <= cfg.cache.admit_max_violations
        if (self.cache is not None and trace["external_retrieval"] and fused.context and ok
                and gen["confidence"] >= cfg.cache.admit_min_safe_score):
            self.cache.add(query, fused.context, self._cache_record(fused))
            trace["cache_admitted"] = True
        if (self.anchors is not None and best.violations == 0
                and gen["confidence"] >= cfg.tfams.anchor_min_safe_score):
            self.anchors.add({"query": query, "answer": answer, "context": fused.context[:4000],
                              "safe_score": gen["safe_score"], "confidence": gen["confidence"],
                              "evidence_dates": [d.date for d in fused.selected if d.date]})
        if self.tfams is not None and cfg.tfams.online_update and mod.mode == "volatile":
            t0 = time.time()
            result["tfams"]["edit"] = self.tfams.volatile_edit(gen["prompt"], best.text)
            timings["edit"] = time.time() - t0

        timings["total"] = time.time() - t_start
        result["timings"] = timings
        return result
