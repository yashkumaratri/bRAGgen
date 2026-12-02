"""MC-dropout uncertainty metrics (Supplementary Methods).

    p_i ∝ exp(-NLL_i / T)            (paper: T = 1)
    H   = -sum_i p_i log p_i
    safe score sigma = 1 - H / log S  (higher = more confident)
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np


def uncertainty_metrics(nlls: Sequence[float], temperature: float = 1.0) -> Dict[str, float]:
    x = -np.asarray(nlls, dtype=np.float64) / max(temperature, 1e-8)
    S = len(x)
    if S == 0:
        return {"entropy": float("nan"), "safe_score": 0.0, "probs": []}
    x = x - x.max()                      # numerically stable softmax
    p = np.exp(x) / np.exp(x).sum()
    H = float(-(p * np.log(p + 1e-12)).sum())
    safe = 1.0 if S == 1 else float(1.0 - H / math.log(S))
    return {"entropy": H, "safe_score": min(max(safe, 0.0), 1.0), "probs": p.tolist()}


def sample_dispersion(embeddings: np.ndarray) -> float:
    """Mean pairwise cosine distance between sample embeddings (diagnostic only)."""
    n = len(embeddings)
    if n < 2:
        return 0.0
    S = embeddings @ embeddings.T
    iu = np.triu_indices(n, 1)
    return float(np.mean(1.0 - S[iu]))


def summarize(values: List[float]) -> Dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std()), "min": float(a.min()),
            "max": float(a.max())} if len(a) else {}
