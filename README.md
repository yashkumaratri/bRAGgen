# bRAGgen

Temporally anchored retrieval-augmented generation for metabolic and bariatric surgery (MBS)
patient education.

> Atri YK, Hartvigsen T, Lee Y, Okrainec A, Kermansaravi M, Shahabi S, Leite S, O'Kane M,
> Cohen R, Shin TH. *A Temporally Anchored Retrieval-Augmented Generation Framework for
> Metabolic and Bariatric Surgery Patient Education: An IFSO Artificial Intelligence Task Force
> Multinational Validation Study.* Obesity Surgery 36:3188–3198 (2026).
> https://doi.org/10.1007/s11695-026-08746-7

## Pipeline

| Step | Paper module | Code |
|---|---|---|
| 1 | Semantic knowledge cache, `C(q) = argmax cos(q, q_j) s.t. ≥ τc=0.7`; eviction `ψ = α f_u + (1−α) e^{−t/β}`, α=0.6, 500 entries | `braggen/cache.py` |
| 2 | Multi-source evidence retrieval (PubMed + curated web) | `braggen/retrieval/` |
| 3 | Graph-based fusion: 4 relations, `H_new = Σ_r tanh(α_r)·Attn_r(H;A_r) + H`, salience `cos(h_i, mean h)`, top-k=6 | `braggen/fusion.py` |
| 4 | TFAMS: `S_j = μ_j / (σ_j² + ε)` over K Fisher snapshots → stability-aware modulation | `braggen/tfams.py` |
| 5 | Uncertainty-aware generation: S=6 MC-dropout samples, `p_i ∝ exp(−NLL_i)`, entropy, safe score `1 − H/log S` | `braggen/model.py`, `braggen/uncertainty.py` |
| 6 | Constraint reranking: `Score = −NLL − λ·v`, λ=0.5 | `braggen/constraints.py` |
| 7 | Sanitisation, 120-word cap | `braggen/postprocess.py` |
| 8 | Logging and temporal checkpointing (cache admission, anchor log) | `braggen/pipeline.py` |

Every result row records the fused context, salience scores, all candidate samples with NLLs and
violations, uncertainty metrics, the TFAMS stability signal and per-stage timings.

## Install

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # optional
cp .env.example .env && chmod 600 .env    # fill in HF_TOKEN, NCBI_EMAIL, Slurm settings, paths
set -a; . ./.env; set +a                  # for local (non-Slurm) runs
python -m unittest discover -s tests      # CPU tests, no downloads
```

## Running

All secrets, paths and cluster settings live in `.env` (template: `.env.example`, never committed).
`slurm/submit.sh` loads it and calls `sbatch`, which takes the account, partition, GPU request and
constraint from the `SBATCH_*` variables, so the job scripts contain no site-specific settings.
YAML configs may use `${VAR}` / `${VAR:-default}`; `configs/paper.yaml` reads the LoRA adapter path
from `BRAGGEN_ADAPTER`.

```bash
# 1. TFAMS calibration (offline, once per model/adapter)
slurm/submit.sh slurm/build_fisher.sbatch configs/full.yaml runs/fisher

# 2. Percentile calibration on held-out questions (two passes -> calibration.json)
slurm/submit.sh slurm/calibrate.sbatch runs/calib --exclude-ids-file runs/eval/sampled_ids.txt

# 3. Full bRAGgen as published: LoRA adapter + TFAMS + calibration (resumable)
slurm/submit.sh slurm/run_batch.sbatch runs/llama3_paper --config configs/paper.yaml

# Same pipeline without the adapter/calibration (configs/full.yaml)
slurm/submit.sh slurm/run_batch.sbatch runs/llama3_full --config configs/full.yaml

# Another base model
slurm/submit.sh slurm/run_batch.sbatch runs/qwen_full --config configs/full.yaml \
    --config configs/models/qwen2.5-7b.yaml
```

Outputs in `<out>/`: `results.jsonl` (one JSON object per question), `summary.csv`,
`config.yaml` (the resolved config and its fingerprint), `run.log`, `errors.jsonl`,
`anchors.jsonl` and `cache/`.

### Paper configurations

| Paper | Command |
|---|---|
| Zero-shot (Table 1) | `--config configs/ablation/zero_shot.yaml` |
| Context-prompted | `--config configs/ablation/zero_shot.yaml --context-col context` |
| Fine-tuned | `--config configs/ablation/zero_shot.yaml --set model.adapter=<lora dir>` |
| Table 4 rows | `configs/ablation/1_cache.yaml` … `5_tfams.yaml` (each includes the previous) |
| Expert-evaluation subset | add `--ids-file <file with the 105 row ids>` |

`1_cache.yaml` has retrieval disabled, so it needs a pre-populated cache:
`--set cache.dir=runs/<previous run>/cache --set cache.persist=false`.

## TFAMS calibration

The supplement names three implicit temporal anchors. `scripts/build_fisher.py` builds one kind of
snapshot for each:

* `pubmed` uses retrieved abstracts, bucketed by publication period. Each bucket is one
  checkpoint `t_k`.
* `interactions` uses `anchors.jsonl` from earlier runs: high-confidence, violation-free
  interactions bucketed by time.
* `corpus` uses reference text, such as guidelines or textbooks converted to `.txt`, as the
  frozen-prior snapshot.

`build_fisher.py stats` combines all snapshots into `stability.pt`.

## Implementation notes (where the supplement is not explicit)

* **Query stability signal.** The supplement says TFAMS "estimates the temporal stability of the
  query's semantic content using the precomputed Fisher trajectory". We use the Fisher-weighted
  mean stability of the parameters the query engages: `s(q) = Σ_j g_j² Ŝ_j / Σ_j g_j²`, where
  `g = ∇θ NLL(q)` and `Ŝ_j` is the rank percentile of `S_j`. This takes one backward pass and no
  weight update; tests verify that weights are unchanged. A query with `s ≥ τ` (default 0.55) is
  *stable*: temperature ×0.6, λ ×2, strict reranking. Otherwise it is *volatile*: external
  retrieval is forced and the context budget is ×1.5.
* **Tracked parameters.** By default the LoRA parameters are tracked (`tfams.param_pattern:
  lora_`). Without an adapter, choose a base-model subset (see `configs/models/README.md`).
* **Optional volatile-subspace edits** (`tfams.online_update`, off by default) implement the
  supplement's note that TFAMS "can guide safe fine-tuning by restricting updates to the subspace
  of volatile parameters", with an EWC penalty weighted by `lambda_ewc`.
* **Fusion weights.** The paper calls `α_r` learnable but describes no training. A zero init
  makes `tanh(α_r) = 0` and the module becomes an identity map, so `α_r` starts at 0.5 and the
  projections at identity (`fusion.proj_init`). Nodes with no neighbours for a relation receive a
  zero message instead of NaN.
* **Embedder.** The default is `FremyCompany/BioLORD-2023` (768-d, biomedical, trained for
  semantic similarity). Bio_ClinicalBERT is not a sentence model: in our tests every pair of
  different questions scored ≥ 0.7 and every pair of documents > 0.75, so the cache would match
  everything and the similarity relation was a complete graph. `S-PubMedBert-MS-MARCO` behaved
  the same way. With BioLORD, unrelated questions average 0.24 (0.4% ≥ 0.7) and paraphrases score
  0.69–0.89. Check BioLORD's licence before release; `all-mpnet-base-v2` (Apache-2.0) behaves
  similarly.
* **Cache entries** store the selected evidence documents individually, with PMIDs and dates. A
  hit expands back into those documents, so they are fused like any other evidence. If TFAMS
  forces retrieval and an article is fetched again, the fresh PubMed copy replaces the cached
  one. The trace records the matched cached query (`cache_matched_query`).
* **Cache matching** uses query–query similarity as in the paper. `f_u` is normalised by the
  maximum use count so both eviction terms lie in [0, 1]. β (decay constant) is not given in the
  paper; the default is 168 h.
* **Deferral to retrieval.** If the context came only from the cache and the safe score is below
  `uncertainty.safe_threshold`, the system retrieves externally and regenerates once.
* **Percentile calibration** (`calibration_path`, `braggen/calibration.py`). The paper's safe score
  (`p_i ∝ exp(−NLL_i)`) was 0.000–0.002 on every question in our first run, because the six
  samples' mean NLLs differ by only about 0.1. TFAMS's `s(q)` was 0.03–0.09 on every question,
  because `S_j = μ_j/σ_j²` falls as Fisher magnitude rises. Fixed thresholds therefore never fired.
  The formulas are kept, and each value is mapped to its percentile among held-out calibration
  questions. Thresholds are percentiles: defer below 0.3, admit to cache and anchor log at or
  above 0.7, TFAMS stable at or above τ = 0.55.
  The safe score is ranked against calibration queries in the same TFAMS mode. Stable queries
  sample at temperature 0.15 instead of 0.25; their samples are more alike, so their raw safe
  score is lower. Against a pooled distribution half of all stable queries fell below the
  deferral threshold. `slurm/calibrate.sbatch` therefore runs twice: an uncalibrated pass that
  yields the TFAMS distribution, then a pass with realistic modes that yields
  `safe_score|stable` and `safe_score|volatile`.
  Note that the paper's safe score measures how unequal the six samples' likelihoods are, not
  whether the samples agree. Anything that makes samples more alike (lower temperature) lowers it.
* **Answer leakage.** For PubMedQA-derived questions, the source article is excluded from
  retrieval by default (`retrieval.exclude_source_pmid`).
* `no_repeat_ngram_size` defaults to 0. Values above 0 break up multi-token medical terms (for
  example "adiponectin").
