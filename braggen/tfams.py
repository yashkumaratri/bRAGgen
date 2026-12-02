"""Temporal Fisher Anchoring with Mechanism Selectivity (TFAMS).

From the Supplementary Methods ("Temporal Stability-Aware Inference"):

* Diagonal Fisher scores F_j(t_k) are estimated offline at K temporal checkpoints and
  stored as time-indexed snapshots.
* Per-parameter temporal stability:

      S_j = mu_j / (sigma_j^2 + eps),
      mu_j = 1/K sum_k F_j(t_k),   sigma_j^2 = 1/K sum_k (F_j(t_k) - mu_j)^2

  High S_j = stable clinical mechanism; low S_j = historically volatile knowledge.
* At inference TFAMS never changes weights. It estimates a stability signal s for the
  query and modulates generation: stable -> lower temperature + stricter constraints;
  volatile -> more reliance on retrieved evidence.
* High-confidence, constraint-compliant interactions are logged as anchors for future
  Fisher snapshots (closed loop).

Implementation choices where the supplement is not explicit (documented in README):

* S_j is mapped to [0, 1] by its rank percentile over all tracked parameters (S_hat_j), so
  the threshold tau lives on a fixed scale (paper: stable for tau in 0.45-0.65).
* Query stability is the Fisher-weighted mean stability of the parameters the query
  engages:  s(q) = sum_j g_j^2 S_hat_j / sum_j g_j^2,  g = d NLL(q) / d theta.
  This needs one forward/backward pass over the query tokens; no update is applied.
* Snapshots are built from the three implicit anchors named in the supplement: retrieved
  PubMed evidence bucketed by publication period, logged expert-validated interactions
  bucketed by time, and a reference corpus representing the frozen prior
  (see scripts/build_fisher.py).
* The optional volatile-subspace edit (``online_update``) implements the supplement's
  remark that TFAMS "can guide safe fine-tuning by restricting updates to the subspace of
  volatile parameters", with an EWC penalty weighted by lambda_ewc. It is off by default.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------- params
def tracked_parameters(model, pattern: str) -> Dict[str, torch.nn.Parameter]:
    rx = re.compile(pattern)
    params = {n: p for n, p in model.named_parameters() if rx.search(n)}
    if not params:
        raise ValueError(
            f"TFAMS param_pattern {pattern!r} matched no parameters. With a LoRA adapter use "
            f"'lora_'; for a bare base model choose a subset, e.g. "
            f"'layers\\.(2[4-9]|3[01])\\.mlp\\.down_proj'.")
    return params


class _GradScope:
    """Temporarily enable grads on the tracked parameters only (eval mode, no dropout)."""

    def __init__(self, model, params: Dict[str, torch.nn.Parameter]):
        self.model, self.params = model, params

    def __enter__(self):
        self.prev_req = {n: p.requires_grad for n, p in self.params.items()}
        self.prev_train = self.model.training
        self.model.eval()
        for p in self.params.values():
            p.requires_grad_(True)
            p.grad = None
        return self

    def __exit__(self, *exc):
        for n, p in self.params.items():
            p.grad = None
            p.requires_grad_(self.prev_req[n])
        self.model.train(self.prev_train)
        return False


def _lm_loss(lm, prompt: str, target: Optional[str] = None, max_tokens: int = 512) -> torch.Tensor:
    """Mean token NLL of ``target`` given ``prompt`` (or of ``prompt`` itself if no target)."""
    tok = lm.tokenizer
    p_ids = tok(prompt, add_special_tokens=target is None, return_tensors="pt")["input_ids"][0]
    if target is None:
        ids = p_ids[:max_tokens]
        labels = ids.clone()
    else:
        t_ids = tok(target, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        t_ids = t_ids[: max_tokens // 2]
        p_ids = p_ids[-(max_tokens - len(t_ids)):]
        ids = torch.cat([p_ids, t_ids])
        labels = ids.clone()
        labels[: len(p_ids)] = -100
    ids, labels = ids.unsqueeze(0).to(lm.device), labels.unsqueeze(0).to(lm.device)
    return lm.model(input_ids=ids, labels=labels).loss


# ---------------------------------------------------------------------------- Fisher
@dataclass
class FisherSnapshot:
    time: str                       # ISO date of the checkpoint t_k
    anchor: str                     # pubmed | interactions | prior | ...
    n_examples: int
    fisher: Dict[str, torch.Tensor]
    meta: Dict

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"time": self.time, "anchor": self.anchor, "n_examples": self.n_examples,
                    "meta": self.meta, "fisher": {k: v.half() for k, v in self.fisher.items()}}, path)

    @classmethod
    def load(cls, path: str) -> "FisherSnapshot":
        d = torch.load(path, map_location="cpu")
        return cls(d["time"], d["anchor"], d["n_examples"],
                   {k: v.float() for k, v in d["fisher"].items()}, d.get("meta", {}))


def estimate_fisher(lm, examples: Sequence[Tuple[str, Optional[str]]], pattern: str,
                    max_tokens: int = 512, scale: float = 1e6) -> Dict[str, torch.Tensor]:
    """Empirical diagonal Fisher E[(d log p / d theta)^2] over ``examples`` = [(prompt, target)].

    One backward pass per example (batch size 1), so squares are per-example as required.
    ``scale`` keeps fp16 storage of tiny values from underflowing (cancels in S_j ranks).
    """
    params = tracked_parameters(lm.model, pattern)
    acc = {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in params.items()}
    n_ok = 0
    with _GradScope(lm.model, params):
        for prompt, target in examples:
            lm.model.zero_grad(set_to_none=True)
            try:
                loss = _lm_loss(lm, prompt, target, max_tokens)
            except Exception as e:
                logger.warning("Fisher example skipped: %s", e)
                continue
            if not torch.isfinite(loss):
                continue
            loss.backward()
            for n, p in params.items():
                if p.grad is not None:
                    acc[n] += (p.grad.detach().float() ** 2).cpu()
            n_ok += 1
    if n_ok == 0:
        raise RuntimeError("No valid examples for Fisher estimation")
    return {n: a * (scale / n_ok) for n, a in acc.items()}


# ---------------------------------------------------------------------------- stability
class StabilityStats:
    """mu, sigma^2, S = mu / (sigma^2 + eps) and its rank-percentile S_hat in [0, 1]."""

    def __init__(self, s_hat: Dict[str, torch.Tensor], meta: Dict):
        self.s_hat = s_hat
        self.meta = meta

    @classmethod
    def from_snapshots(cls, snaps: Sequence[FisherSnapshot], eps: float = 1e-8) -> "StabilityStats":
        if not snaps:
            raise ValueError("Need at least one Fisher snapshot")
        if len(snaps) < 2:
            logger.warning("Only one Fisher snapshot: sigma^2 = 0, S_j reduces to mu_j / eps")
        names = sorted(snaps[0].fisher)
        for s in snaps[1:]:
            if sorted(s.fisher) != names:
                raise ValueError("Fisher snapshots track different parameter sets")
        S_parts = []
        for n in names:
            F = torch.stack([s.fisher[n].float() for s in snaps])     # [K, ...]
            mu = F.mean(0)
            var = F.var(0, unbiased=False)
            S_parts.append((mu / (var + eps)).flatten())
        S = torch.cat(S_parts)
        # rank percentile (ties broken by position; fine for continuous scores)
        ranks = torch.empty_like(S)
        ranks[torch.argsort(S)] = torch.arange(len(S), dtype=S.dtype)
        pct = ranks / max(len(S) - 1, 1)
        s_hat, off = {}, 0
        for n, part in zip(names, S_parts):
            s_hat[n] = pct[off: off + part.numel()].view_as(snaps[0].fisher[n]).half()
            off += part.numel()
        meta = {"K": len(snaps), "times": [s.time for s in snaps], "anchors": [s.anchor for s in snaps],
                "n_params": int(len(S)), "eps": eps,
                "S_quantiles": {q: float(torch.quantile(S[torch.randperm(len(S))[:1_000_000]], q))
                                for q in (0.05, 0.25, 0.5, 0.75, 0.95)}}
        return cls(s_hat, meta)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"s_hat": self.s_hat, "meta": self.meta}, path)

    @classmethod
    def load(cls, path: str) -> "StabilityStats":
        d = torch.load(path, map_location="cpu")
        return cls(d["s_hat"], d["meta"])


# ---------------------------------------------------------------------------- inference
@dataclass
class Modulation:
    stability: Optional[float]         # value compared with tau (percentile if calibrated)
    mode: str                          # "stable" | "volatile" | "off"
    stability_raw: Optional[float] = None
    temperature_scale: float = 1.0
    lambda_scale: float = 1.0
    strict: Optional[bool] = None
    context_scale: float = 1.0
    force_retrieval: bool = False

    def as_dict(self) -> Dict:
        return dict(self.__dict__)


class TFAMS:
    def __init__(self, cfg, lm, calibration=None):
        self.cfg = cfg
        self.lm = lm
        self.calibration = calibration if (calibration is not None
                                           and calibration.has("tfams_stability")) else None
        self.stats = StabilityStats.load(cfg.stability_path)
        self.params = tracked_parameters(lm.model, cfg.param_pattern)
        missing = set(self.params) - set(self.stats.s_hat)
        if missing:
            raise ValueError(f"Stability stats missing {len(missing)} tracked params "
                             f"(e.g. {sorted(missing)[:2]}); rebuild with the same model/adapter")
        dev = lm.device
        self._s_hat = {n: self.stats.s_hat[n].to(dev, torch.float32) for n in self.params}
        self._theta0 = None
        self._opt = None
        logger.info("TFAMS loaded: K=%s snapshots, %s params", self.stats.meta.get("K"),
                    self.stats.meta.get("n_params"))

    def query_stability(self, query: str) -> float:
        with _GradScope(self.lm.model, self.params):
            loss = _lm_loss(self.lm, query, None, self.cfg.max_query_tokens)
            loss.backward()
            num = torch.zeros((), device=self.lm.device)
            den = torch.zeros((), device=self.lm.device)
            for n, p in self.params.items():
                if p.grad is None:
                    continue
                g2 = p.grad.detach().float() ** 2
                num += (g2 * self._s_hat[n]).sum()
                den += g2.sum()
        return float(num / den) if den > 0 else 0.5

    def modulate(self, query: str) -> Modulation:
        raw = self.query_stability(query)
        s = self.calibration.percentile("tfams_stability", raw) if self.calibration else raw
        c = self.cfg
        if s >= c.tau:
            return Modulation(s, "stable", raw, temperature_scale=c.stable_temperature_scale,
                              lambda_scale=c.stable_lambda_scale, strict=c.stable_strict)
        return Modulation(s, "volatile", raw, context_scale=c.volatile_context_scale,
                          force_retrieval=c.volatile_force_retrieval)

    # ------------------------------------------------------------ optional edits
    def volatile_edit(self, prompt: str, target: str) -> Dict:
        """One gradient step restricted to volatile parameters (S_hat < tau) with an EWC
        penalty lambda_ewc * sum_j S_hat_j (theta_j - theta0_j)^2. Off unless
        cfg.online_update is True."""
        if self._theta0 is None:
            self._theta0 = {n: p.detach().clone() for n, p in self.params.items()}
            self._opt = torch.optim.AdamW(list(self.params.values()), lr=self.cfg.edit_lr)
        with _GradScope(self.lm.model, self.params):
            loss = _lm_loss(self.lm, prompt, target, 1024)
            ewc = sum((self._s_hat[n] * (p - self._theta0[n]) ** 2).sum()
                      for n, p in self.params.items())
            total = loss + self.cfg.lambda_ewc * ewc
            total.backward()
            for n, p in self.params.items():
                if p.grad is not None:
                    p.grad.mul_((self._s_hat[n] < self.cfg.tau).to(p.grad.dtype))
            torch.nn.utils.clip_grad_norm_(list(self.params.values()), 1.0)
            self._opt.step()
            self._opt.zero_grad(set_to_none=True)
        return {"loss": float(loss), "ewc": float(ewc)}


# ---------------------------------------------------------------------------- anchors
class AnchorLog:
    """Append-only log of high-confidence, constraint-compliant interactions (step 8)."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def add(self, record: Dict) -> None:
        record = {"time": _dt.datetime.now().isoformat(timespec="seconds"), **record}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def read(path: str) -> List[Dict]:
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]


def bucket_by_time(records: Iterable[Dict], key: str, n_buckets: int) -> List[Tuple[str, List[Dict]]]:
    """Split records into ``n_buckets`` equal-size, time-ordered groups -> [(t_k, group)]."""
    recs = sorted((r for r in records if r.get(key)), key=lambda r: str(r[key]))
    if not recs:
        return []
    n_buckets = max(1, min(n_buckets, len(recs)))
    size = -(-len(recs) // n_buckets)
    out = []
    for i in range(0, len(recs), size):
        grp = recs[i: i + size]
        out.append((str(grp[-1][key]), grp))
    return out
