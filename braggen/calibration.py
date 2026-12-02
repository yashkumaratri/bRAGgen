"""Percentile calibration of the safe score and the TFAMS stability signal.

Both signals follow the paper's formulas, but their raw scales are degenerate:

* safe score  sigma = 1 - H/log S  with p_i ∝ exp(-NLL_i) is ~0 for every query, because the
  six samples' mean token NLLs differ by only ~0.1 nats;
* TFAMS  s(q) = sum g^2 S_hat / sum g^2  is ~0.03-0.09 for every query, because
  S_j = mu_j / sigma_j^2 falls as Fisher magnitude grows, and queries load on high-Fisher
  parameters.

A fixed absolute threshold on either signal therefore never (or always) fires. We keep the
formulas and express each value as its percentile within a calibration distribution, collected
by running the pipeline uncalibrated on held-out questions (scripts/make_calibration.py).
Thresholds (uncertainty.safe_threshold, cache.admit_min_safe_score,
tfams.anchor_min_safe_score, tfams.tau) then read as "fraction of calibration queries below".

The safe score is also calibrated per TFAMS mode (``safe_score|stable``,
``safe_score|volatile``). Stable queries are sampled at a lower temperature, which makes the six
samples more alike and lowers the raw safe score. Ranking them against volatile queries would
mark most stable queries as low-confidence. Collecting per-mode distributions needs a
calibration run whose TFAMS modes are realistic, i.e. run with a TFAMS calibration in place
(slurm/calibrate.sbatch does this in two stages). A group with fewer than ``MIN_GROUP``
calibration values falls back to the pooled distribution.
"""
from __future__ import annotations

import bisect
import json
import os
from typing import Dict, Iterable, List, Optional

SIGNALS = ("safe_score", "tfams_stability")
MIN_GROUP = 20


class Calibration:
    def __init__(self, dists: Dict[str, List[float]], meta: Optional[Dict] = None):
        self.dists = {k: sorted(float(x) for x in v) for k, v in dists.items() if v}
        self.meta = meta or {}

    def has(self, name: str) -> bool:
        return name in self.dists

    def reference(self, name: str, group: Optional[str] = None) -> Optional[str]:
        """Key of the distribution used for ``name`` in ``group`` (None if uncalibrated)."""
        if group is not None and len(self.dists.get(f"{name}|{group}", [])) >= MIN_GROUP:
            return f"{name}|{group}"
        return name if name in self.dists else None

    def percentile(self, name: str, value: Optional[float],
                   group: Optional[str] = None) -> Optional[float]:
        """Mid-rank percentile in [0, 1] of ``value`` within the calibration distribution
        (the ``group`` one when it has enough values, otherwise the pooled one)."""
        key = self.reference(name, group)
        if value is None or key is None:
            return value
        d = self.dists[key]
        lo = bisect.bisect_left(d, value)
        hi = bisect.bisect_right(d, value)
        return (lo + hi) / (2.0 * len(d))

    # ------------------------------------------------------------------ io
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({"meta": self.meta, "distributions": self.dists}, f, indent=1)

    @classmethod
    def load(cls, path: Optional[str]) -> Optional["Calibration"]:
        if not path:
            return None
        with open(path) as f:
            d = json.load(f)
        return cls(d["distributions"], d.get("meta"))

    @classmethod
    def from_results(cls, rows: Iterable[Dict], meta: Optional[Dict] = None) -> "Calibration":
        dists: Dict[str, List[float]] = {"safe_score": [], "tfams_stability": []}
        n = 0
        for r in rows:
            n += 1
            u, t = r.get("uncertainty", {}), r.get("tfams", {})
            safe = u.get("safe_score")
            if safe is not None:
                dists["safe_score"].append(safe)
                mode = t.get("mode")
                if mode in ("stable", "volatile"):
                    dists.setdefault(f"safe_score|{mode}", []).append(safe)
            s = t.get("stability_raw", t.get("stability"))
            if s is not None:
                dists["tfams_stability"].append(s)
        return cls(dists, {"n_rows": n, **(meta or {})})
