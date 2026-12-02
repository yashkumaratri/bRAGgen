"""Semantic knowledge cache (Supplementary Methods, "Semantic knowledge caching").

Stores query–document pairs (q_i, d_i). Lookup matches the *incoming query* against the
*stored query embeddings*:

    C(q) = argmax_{d_j} cos(q, q_j)   s.t.  cos(q, q_j) >= tau_c        (tau_c = 0.7)

Eviction removes the entry with the lowest

    psi(d_k) = alpha * f_u(d_k) + (1 - alpha) * exp(-t / beta)          (alpha = 0.6)

where f_u is access frequency (normalised by the max frequency in the cache so both terms
lie in [0, 1]) and t is time since last use.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

try:  # faiss is optional; a numpy index is used otherwise
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None


@dataclass
class CacheEntry:
    query: str
    document: str
    meta: Dict = field(default_factory=dict)
    uses: int = 0
    created: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)


@dataclass
class CacheHit:
    entry_id: int
    similarity: float
    entry: CacheEntry


class SemanticCache:
    def __init__(self, cfg, embedder, clock=time.time):
        self.cfg = cfg
        self.embedder = embedder
        self.clock = clock
        self.entries: Dict[int, CacheEntry] = {}
        self.vectors: Dict[int, np.ndarray] = {}
        self.next_id = 0
        self._index = None
        if cfg.persist and cfg.dir:
            os.makedirs(cfg.dir, exist_ok=True)
            self._load()
        self._rebuild_index()

    def __len__(self) -> int:
        return len(self.entries)

    # ------------------------------------------------------------------ index
    def _rebuild_index(self) -> None:
        ids = sorted(self.entries)
        self._ids = np.array(ids, dtype=np.int64)
        if not ids:
            self._mat = np.zeros((0, self.embedder.dim), dtype=np.float32)
            self._index = None
            return
        self._mat = np.stack([self.vectors[i] for i in ids]).astype(np.float32)
        if faiss is not None:
            idx = faiss.IndexIDMap2(faiss.IndexFlatIP(self._mat.shape[1]))
            idx.add_with_ids(self._mat, self._ids)
            self._index = idx
        else:
            self._index = None

    def _search(self, q: np.ndarray, k: int):
        if len(self._ids) == 0:
            return [], []
        k = min(k, len(self._ids))
        if self._index is not None:
            D, I = self._index.search(q[None, :].astype(np.float32), k)
            return I[0].tolist(), D[0].tolist()
        sims = self._mat @ q
        order = np.argsort(-sims)[:k]
        return self._ids[order].tolist(), sims[order].tolist()

    # ------------------------------------------------------------------ API
    def lookup(self, query: str, top_k: Optional[int] = None) -> List[CacheHit]:
        q = self.embedder.encode_one(query)
        ids, sims = self._search(q, top_k or self.cfg.top_k)
        now = self.clock()
        hits = []
        for i, s in zip(ids, sims):
            if i < 0 or i not in self.entries or s < self.cfg.tau_c:
                continue
            e = self.entries[i]
            e.uses += 1
            e.last_used = now
            hits.append(CacheHit(int(i), float(s), e))
        if hits and self.cfg.persist:
            self._save()
        return hits

    def add(self, query: str, document: str, meta: Optional[Dict] = None) -> int:
        now = self.clock()
        eid = self.next_id
        self.next_id += 1
        self.entries[eid] = CacheEntry(query=query, document=document, meta=meta or {},
                                       created=now, last_used=now)
        self.vectors[eid] = self.embedder.encode_one(query)
        while len(self.entries) > self.cfg.capacity:
            victim = min(self.entries, key=lambda k: (self.eviction_score(k, now), k))
            del self.entries[victim]
            del self.vectors[victim]
        self._rebuild_index()
        if self.cfg.persist:
            self._save()
        return eid

    def eviction_score(self, eid: int, now: Optional[float] = None) -> float:
        now = self.clock() if now is None else now
        e = self.entries[eid]
        max_uses = max((x.uses for x in self.entries.values()), default=0)
        f_u = e.uses / max_uses if max_uses > 0 else 0.0
        t_hours = max(0.0, now - e.last_used) / 3600.0
        a = self.cfg.alpha
        return a * f_u + (1.0 - a) * math.exp(-t_hours / self.cfg.beta_hours)

    # ------------------------------------------------------------------ persistence
    def _paths(self):
        return (os.path.join(self.cfg.dir, "entries.jsonl"),
                os.path.join(self.cfg.dir, "vectors.npy"))

    def _save(self) -> None:
        ep, vp = self._paths()
        ids = sorted(self.entries)
        tmp = ep + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps({"next_id": self.next_id, "dim": self.embedder.dim}) + "\n")
            for i in ids:
                f.write(json.dumps({"id": i, **asdict(self.entries[i])}, ensure_ascii=False) + "\n")
        os.replace(tmp, ep)
        mat = np.stack([self.vectors[i] for i in ids]) if ids else np.zeros((0, self.embedder.dim))
        np.save(vp + ".tmp.npy", mat.astype(np.float32))
        os.replace(vp + ".tmp.npy", vp)

    def _load(self) -> None:
        ep, vp = self._paths()
        if not (os.path.exists(ep) and os.path.exists(vp)):
            return
        with open(ep, encoding="utf-8") as f:
            header = json.loads(f.readline())
            rows = [json.loads(l) for l in f if l.strip()]
        mat = np.load(vp)
        if header.get("dim") != self.embedder.dim or len(rows) != len(mat):
            logger.warning("Cache at %s is incompatible with the embedder; starting empty",
                           self.cfg.dir)
            return
        for r, v in zip(rows, mat):
            eid = r.pop("id")
            self.entries[eid] = CacheEntry(**r)
            self.vectors[eid] = v
        self.next_id = header.get("next_id", max(self.entries, default=-1) + 1)
        logger.info("Loaded %d cache entries from %s", len(self.entries), self.cfg.dir)
