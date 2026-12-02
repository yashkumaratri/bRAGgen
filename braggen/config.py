"""Configuration for bRAGgen.

All hyper-parameters named in the Supplementary Methods are exposed here with the
paper's values as defaults (tau_c = 0.7, alpha = 0.6, cache capacity 500, similarity
edge threshold 0.75, keyword overlap >= 2, k = 6, S = 6, lambda = 0.5, 120-word cap).

Configs are YAML files that are deep-merged over these defaults; individual values can
be overridden on the command line with ``--set section.key=value``.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ModelConfig:
    name: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    adapter: Optional[str] = None          # path to a LoRA adapter (domain adaptation), or None
    dtype: str = "bfloat16"
    device_map: str = "auto"
    attn_implementation: Optional[str] = None   # e.g. "flash_attention_2" / "sdpa"
    hf_token_env: str = "HF_TOKEN"         # token is read from this env var, never hard-coded
    max_input_tokens: int = 3072
    trust_remote_code: bool = False


@dataclass
class EmbedderConfig:
    # "domain-adapted SentenceTransformer", 768-d (Supplementary Methods). BioLORD-2023 is a
    # biomedical STS-trained model whose cosine scale suits the paper's thresholds: unrelated
    # questions score ~0.24 (0.4% >= tau_c=0.7), paraphrases 0.69-0.89. Bio_ClinicalBERT (the
    # original choice) is not a sentence model: every query pair scored >= 0.7 and every
    # document pair > 0.75, collapsing the cache and the similarity relation.
    name: str = "FremyCompany/BioLORD-2023"
    device: Optional[str] = None
    batch_size: int = 16


@dataclass
class CacheConfig:
    enabled: bool = True
    dir: str = "runs/cache"
    capacity: int = 500
    tau_c: float = 0.7                    # query-query cosine threshold
    alpha: float = 0.6                    # eviction: alpha*f_u + (1-alpha)*exp(-t/beta)
    beta_hours: float = 168.0             # recency decay constant (not given in paper)
    top_k: int = 1                        # paper: argmax (single best entry)
    # Admission rule: "pass clinical constraint checks and exhibit high generation confidence"
    admit_min_safe_score: float = 0.7      # percentile when calibrated (top 30%)
    admit_max_violations: int = 0
    persist: bool = True


@dataclass
class RetrievalConfig:
    enabled: bool = True
    pubmed: bool = True
    web: bool = False
    email_env: str = "NCBI_EMAIL"
    api_key_env: str = "NCBI_API_KEY"
    years_back: int = 7
    max_results: int = 20                 # PMIDs requested from esearch
    max_docs: int = 6                     # PubMed docs passed on to fusion
    max_keywords: int = 6
    min_interval_sec: float = 0.4         # NCBI: <=3 req/s without key
    # Exclude the PubMedQA source article of a question from retrieval (answer leakage guard).
    exclude_source_pmid: bool = True
    web_domains: List[str] = field(default_factory=lambda: [
        "nih.gov", "asmbs.org", "ifso.com", "mayoclinic.org", "clinicaltrials.gov",
        "jamanetwork.com", "soard.org", "nice.org.uk",
    ])
    web_max_results: int = 3
    web_timeout_sec: float = 15.0
    web_proxy: Optional[str] = None


@dataclass
class FusionConfig:
    enabled: bool = True
    k: int = 6
    sim_threshold: float = 0.75
    keyword_overlap: int = 2
    max_keywords_per_doc: int = 50
    # tanh(alpha_r) relation weights. The paper calls them learnable but specifies no
    # training objective; a zero init makes the module an identity map, so we default to a
    # non-zero init. Order: same_source, high_similarity, shared_keyword, pubmed_priority.
    alpha_init: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5, 0.5])
    # "identity": Q=K=V=W_r=I (deterministic, parameter-free attention on embeddings)
    # "random":   small random init (seeded) - only meaningful after training
    proj_init: str = "identity"
    seed: int = 0
    dedup_threshold: float = 0.98          # drop near-duplicate documents before fusion
    doc_chars: int = 1200                  # per-document truncation
    separator: str = "\n---\n"


@dataclass
class GenerationConfig:
    num_samples: int = 6                   # S
    max_new_tokens: int = 256
    temperature: float = 0.25
    top_p: float = 0.9
    repetition_penalty: float = 1.05
    no_repeat_ngram_size: int = 0          # >0 garbles multi-token medical terms
    mc_dropout: bool = True                # activate dropout modules during sampling
    mc_dropout_p: Optional[float] = None   # override dropout prob for MC sampling (None = model's)
    nll_under_dropout: bool = False        # score samples with dropout active as well
    batch_samples: bool = True             # generate all S samples in one generate() call
    seed: Optional[int] = None


@dataclass
class UncertaintyConfig:
    # p_i ∝ exp(-NLL_i / temperature).  NLL reduction: "mean" (per token) or "sum".
    # Paper: p_i ∝ exp(-NLL_i), i.e. temperature = 1.
    nll_reduction: str = "mean"
    temperature: float = 1.0
    # "defer to retrieval when confidence is insufficient": if safe score < threshold and no
    # external retrieval was done yet (cache hit), retrieve externally and regenerate once.
    defer_to_retrieval: bool = True
    safe_threshold: float = 0.3            # percentile when calibrated (bottom 30% defer)


@dataclass
class ConstraintConfig:
    enabled: bool = True
    lambda_penalty: float = 0.5            # Score = -NLL - lambda * violations
    strict: bool = False                   # prefer fewest violations before score


@dataclass
class TFAMSConfig:
    enabled: bool = False
    stability_path: str = "runs/fisher/stability.pt"
    param_pattern: str = r"lora_"          # regex over parameter names tracked by Fisher
    eps: float = 1e-8
    tau: float = 0.55                      # stability threshold (percentile when calibrated;
                                           # paper: stable over 0.45-0.65)
    max_query_tokens: int = 256
    # high-stability (anchored) behaviour
    stable_temperature_scale: float = 0.6
    stable_lambda_scale: float = 2.0
    stable_strict: bool = True
    # low-stability (volatile / adaptation-permissive) behaviour
    volatile_context_scale: float = 1.5
    volatile_force_retrieval: bool = True
    # closed loop: log high-confidence, violation-free interactions as future anchors
    log_anchors: bool = True
    anchor_min_safe_score: float = 0.7     # percentile when calibrated
    # Optional (off by default; TFAMS proper never changes weights): volatile-subspace edits
    online_update: bool = False
    lambda_ewc: float = 0.6
    edit_lr: float = 2e-5


@dataclass
class PromptConfig:
    system: str = (
        "You are a senior bariatric surgeon with over 20 years of experience. "
        "Answer using current ASMBS/IFSO standards and ICD-11 terminology. "
        "Write as a clinician giving guidance to a patient. "
        "Do not restate the question and do not mention that you are a surgeon or an AI. "
        "Give a detailed explanation in 5-6 sentences, then summarize the advice in one final line."
    )
    context_header: str = "Relevant clinical evidence:"
    max_context_chars: int = 6000
    max_words: int = 120


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    constraints: ConstraintConfig = field(default_factory=ConstraintConfig)
    tfams: TFAMSConfig = field(default_factory=TFAMSConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    # Percentile calibration of safe score and TFAMS stability (braggen/calibration.py). When
    # set, uncertainty.safe_threshold, cache.admit_min_safe_score, tfams.anchor_min_safe_score
    # and tfams.tau are interpreted as percentiles of the calibration distributions.
    calibration_path: Optional[str] = None
    seed: int = 42

    # ------------------------------------------------------------------ helpers
    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def fingerprint(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:10]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        cfg = cls()
        _merge_into(cfg, d or {})
        return cfg


def _merge_into(obj: Any, d: Dict[str, Any], path: str = "") -> None:
    for key, val in d.items():
        if not hasattr(obj, key):
            raise KeyError(f"Unknown config key: {path}{key}")
        cur = getattr(obj, key)
        if dataclasses.is_dataclass(cur):
            if not isinstance(val, dict):
                raise TypeError(f"Config section {path}{key} must be a mapping")
            _merge_into(cur, val, f"{path}{key}.")
        else:
            setattr(obj, key, val)


_ENV = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def _expand_env(x):
    """Expand ``${VAR}`` / ``${VAR:-default}`` in YAML strings (keeps paths and accounts out of
    the repo). An unset variable without a default becomes "" ("" -> null for whole values)."""
    if isinstance(x, dict):
        return {k: _expand_env(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_expand_env(v) for v in x]
    if isinstance(x, str) and "${" in x:
        out = _ENV.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), x)
        return out or None
    return x


def load_config(paths: Optional[List[str]] = None, overrides: Optional[List[str]] = None) -> Config:
    """Load defaults, then deep-merge each YAML in ``paths`` in order, then ``overrides``.

    YAML files may contain ``include: other.yaml`` (relative to the file) to inherit.
    Overrides are ``section.key=value`` strings; values are parsed as YAML scalars.
    """
    import os

    cfg = Config()

    def _apply_file(p: str) -> None:
        with open(p, "r", encoding="utf-8") as f:
            data = _expand_env(yaml.safe_load(f) or {})
        inc = data.pop("include", None)
        if inc:
            for ip in ([inc] if isinstance(inc, str) else inc):
                _apply_file(os.path.join(os.path.dirname(p), ip))
        _merge_into(cfg, data)

    for p in paths or []:
        _apply_file(p)
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"Override must be key=value, got {ov!r}")
        key, raw = ov.split("=", 1)
        nested: Dict[str, Any] = {}
        node = nested
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
        _merge_into(cfg, nested)
    return cfg


def copy_config(cfg: Config) -> Config:
    return copy.deepcopy(cfg)
