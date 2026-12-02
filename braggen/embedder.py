"""Sentence embedder shared by the semantic cache, graph fusion and dedup."""
from __future__ import annotations

import logging
from typing import List, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class Embedder:
    """Thin wrapper returning L2-normalised float32 numpy embeddings."""

    def __init__(self, cfg=None, model=None):
        if model is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedder %s", cfg.name)
            model = SentenceTransformer(cfg.name, device=cfg.device)
        self.model = model
        self.batch_size = getattr(cfg, "batch_size", 16) if cfg is not None else 16

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        X = self.model.encode(list(texts), batch_size=self.batch_size,
                              normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(X, dtype=np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class HashingEmbedder:
    """Deterministic bag-of-words embedder for tests / CPU smoke runs (no downloads)."""

    def __init__(self, dim: int = 256):
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        import re
        import zlib
        X = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", (t or "").lower()):
                X[i, zlib.crc32(w.encode()) % self._dim] += 1.0
        n = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.maximum(n, 1e-12)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


def cosine_matrix(X: np.ndarray) -> np.ndarray:
    return np.clip(X @ X.T, -1.0, 1.0)


def dedup_indices(X: np.ndarray, threshold: float) -> List[int]:
    """Greedy near-duplicate removal; returns indices to keep (first occurrence wins)."""
    keep: List[int] = []
    for i in range(len(X)):
        if all(float(X[i] @ X[j]) < threshold for j in keep):
            keep.append(i)
    return keep
