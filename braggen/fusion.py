"""Multi-source graph-based evidence fusion (Supplementary Methods).

Nodes are documents; four relation types define adjacency matrices A_r:
  r=0 same source, r=1 embedding similarity > 0.75, r=2 shared keywords (overlap >= 2),
  r=3 PubMed priority (edge i -> j whenever j is a PubMed record).

    H_new = sum_r tanh(alpha_r) * Attn_r(H; A_r) + H
    Attn_r(H; A_r) = softmax_masked( (H Wq) W_r (H Wk)^T / sqrt(D) ; A_r ) (H Wv)
    s_i = cos(h_i_new, mean_j h_j_new);  top-k by softmax(s)

Fixes relative to the original implementation: rows without neighbours for a relation
contribute zero (instead of softmax over all -inf -> NaN, which previously flattened every
salience score), near-duplicate documents are removed first, and the default projection
init is the identity so the module is deterministic and non-trivial without training.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn

from .embedder import cosine_matrix, dedup_indices
from .retrieval.base import Document, keyword_set

RELATIONS = ("same_source", "high_similarity", "shared_keyword", "pubmed_priority")


class RelationAttention(nn.Module):
    def __init__(self, dim: int, num_relations: int = 4, alpha_init: Sequence[float] = (0.5,) * 4,
                 proj_init: str = "identity", seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        if proj_init == "identity":
            eye = torch.eye(dim)
            self.W = nn.Parameter(eye.repeat(num_relations, 1, 1).clone())
            self.Wq = nn.Parameter(eye.clone())
            self.Wk = nn.Parameter(eye.clone())
            self.Wv = nn.Parameter(eye.clone())
        else:
            s = 0.02
            self.W = nn.Parameter(torch.randn(num_relations, dim, dim, generator=g) * s)
            self.Wq = nn.Parameter(torch.randn(dim, dim, generator=g) * s)
            self.Wk = nn.Parameter(torch.randn(dim, dim, generator=g) * s)
            self.Wv = nn.Parameter(torch.randn(dim, dim, generator=g) * s)
        self.alpha = nn.Parameter(torch.tensor(list(alpha_init)[:num_relations], dtype=torch.float32))

    def forward(self, H: torch.Tensor, A_list: List[torch.Tensor]) -> torch.Tensor:
        Q, K, V = H @ self.Wq, H @ self.Wk, H @ self.Wv
        scale = 1.0 / math.sqrt(H.size(1))
        out = H.clone()
        for r, A in enumerate(A_list):
            scores = (Q @ self.W[r] @ K.T) * scale
            mask = A > 0
            scores = scores.masked_fill(~mask, float("-inf"))
            has_nb = mask.any(dim=1, keepdim=True)
            attn = torch.softmax(torch.where(has_nb, scores, torch.zeros_like(scores)), dim=-1)
            attn = attn * has_nb                       # isolated rows -> zero message
            if A.dtype.is_floating_point:              # weighted edges (similarity relation)
                attn = attn * torch.where(mask, A, torch.zeros_like(A))
                attn = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-12) * has_nb
            out = out + torch.tanh(self.alpha[r]) * (attn @ V)
        return out


@dataclass
class FusionResult:
    context: str
    selected: List[Document]
    selected_scores: List[float]
    all_scores: List[float]
    debug: Dict[str, Any] = field(default_factory=dict)


class GraphFusion:
    def __init__(self, cfg, embedder):
        self.cfg = cfg
        self.embedder = embedder
        self.attn = RelationAttention(embedder.dim, len(RELATIONS), cfg.alpha_init,
                                      cfg.proj_init, cfg.seed).eval()

    def build_graph(self, docs: List[Document], X: np.ndarray) -> List[torch.Tensor]:
        N = len(docs)
        S = cosine_matrix(X)
        A = np.zeros((len(RELATIONS), N, N), dtype=np.float32)
        kws = [keyword_set(d.keywords, self.cfg.max_keywords_per_doc) for d in docs]
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                if docs[i].source == docs[j].source:
                    A[0, i, j] = 1.0
                if S[i, j] > self.cfg.sim_threshold:
                    A[1, i, j] = S[i, j]
                if len(kws[i] & kws[j]) >= self.cfg.keyword_overlap:
                    A[2, i, j] = 1.0
                if docs[j].source == "pubmed":
                    A[3, i, j] = 1.0
        return [torch.from_numpy(A[0]) > 0, torch.from_numpy(A[1]),
                torch.from_numpy(A[2]) > 0, torch.from_numpy(A[3]) > 0]

    @torch.no_grad()
    def fuse(self, docs: List[Document], k: int = None) -> FusionResult:
        k = k or self.cfg.k
        if not docs:
            return FusionResult("", [], [], [], {"msg": "no_docs"})
        texts = [d.text[: self.cfg.doc_chars * 2] for d in docs]
        X = self.embedder.encode(texts)
        keep = dedup_indices(X, self.cfg.dedup_threshold)
        docs = [docs[i] for i in keep]
        X = X[keep]
        A_list = self.build_graph(docs, X)
        H = torch.from_numpy(X)
        H_new = self.attn(H, A_list)
        mu = H_new.mean(dim=0, keepdim=True)
        sal = torch.nn.functional.cosine_similarity(H_new, mu, dim=-1)
        scores = torch.softmax(torch.nan_to_num(sal, nan=0.0), dim=0)
        idx = torch.topk(scores, k=min(k, len(docs))).indices.tolist()
        selected = [docs[i] for i in idx]
        context = self.cfg.separator.join(d.text[: self.cfg.doc_chars] for d in selected)
        debug = {
            "n_input": len(texts), "n_after_dedup": len(docs), "selected_indices": idx,
            "salience": [round(float(x), 5) for x in sal.tolist()],
            "edges": {name: int((A > 0).sum()) for name, A in zip(RELATIONS, A_list)},
            "sources": [d.source for d in docs],
        }
        return FusionResult(context, selected, [float(scores[i]) for i in idx],
                            scores.tolist(), debug)



def concat_documents(cfg, docs: List[Document]) -> FusionResult:
    """Fusion disabled (ablation): concatenate the first k documents in retrieval order."""
    sel = docs[: cfg.k]
    return FusionResult(cfg.separator.join(d.text[: cfg.doc_chars] for d in sel),
                        sel, [1.0 / max(len(sel), 1)] * len(sel), [], {"msg": "concat"})
