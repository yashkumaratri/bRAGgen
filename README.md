# bRAGgen

Temporally anchored retrieval-augmented generation for metabolic and bariatric surgery (MBS)
patient education.

This repository contains the implementation of the framework described in:

> Atri YK, Hartvigsen T, Lee Y, Okrainec A, Kermansaravi M, Shahabi S, Leite S, O'Kane M,
> Cohen R, Shin TH. *A Temporally Anchored Retrieval-Augmented Generation Framework for
> Metabolic and Bariatric Surgery Patient Education: An IFSO Artificial Intelligence Task Force
> Multinational Validation Study.* Obesity Surgery 36:3188–3198 (2026).
> https://doi.org/10.1007/s11695-026-08746-7

## Overview

bRAGgen answers patient questions about metabolic and bariatric surgery by combining a
domain-adapted language model with up-to-date biomedical evidence. Each query passes through
the following stages:

| Stage | Description | Module |
|---|---|---|
| 1. Semantic cache | Reuses evidence from similar past queries (`τc = 0.7`); eviction `ψ = α f_u + (1−α) e^{−t/β}`, α = 0.6, 500 entries | `braggen/cache.py` |
| 2. Evidence retrieval | PubMed (NCBI E-utilities) and optional curated web sources | `braggen/retrieval/` |
| 3. Graph-based fusion | Four relation types, `H_new = Σ_r tanh(α_r)·Attn_r(H; A_r) + H`, salience `cos(h_i, mean h)`, top-k = 6 | `braggen/fusion.py` |
| 4. TFAMS | Temporal Fisher Anchoring with Mechanism Selectivity: `S_j = μ_j / (σ_j² + ε)` over K Fisher snapshots, stability-aware modulation of generation | `braggen/tfams.py` |
| 5. Uncertainty-aware generation | S = 6 MC-dropout samples, `p_i ∝ exp(−NLL_i)`, entropy, safe score `1 − H / log S` | `braggen/model.py`, `braggen/uncertainty.py` |
| 6. Constraint reranking | `Score = −NLL − λ·v`, λ = 0.5, using bariatric protocol rules | `braggen/constraints.py` |
| 7. Post-processing | Sanitisation and a 120-word limit | `braggen/postprocess.py` |
| 8. Temporal checkpointing | Cache admission and anchor logging of high-confidence interactions | `braggen/pipeline.py` |

## Repository structure

```
braggen/            core package (pipeline, cache, retrieval, fusion, TFAMS, generation)
configs/
  full.yaml         full pipeline without domain adapter
  paper.yaml        full pipeline as published (LoRA adapter, TFAMS, calibration)
  ablation/         zero-shot baseline and cumulative ablations (Table 4)
  models/           alternative base models
scripts/
  run_batch.py      batch inference over a question CSV (resumable)
  build_fisher.py   TFAMS Fisher snapshots and stability statistics
  make_calibration.py  percentile calibration from a calibration run
slurm/              job scripts and submission wrapper
data/questions.csv  question set
tests/              unit and integration tests (CPU only)
```

## Installation

Python 3.9 or later and a CUDA GPU are required for inference.

```bash
git clone <repository-url> && cd braggen
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # optional
```

Run the test suite (CPU only, no downloads):

```bash
python -m unittest discover -s tests
```

## Configuration

Credentials, local paths and cluster settings are read from environment variables. Copy the
template and fill in the values:

```bash
cp .env.example .env
chmod 600 .env
```

| Variable | Purpose |
|---|---|
| `HF_TOKEN` | Hugging Face token for gated models (e.g. Llama 3) |
| `HF_HOME` | Hugging Face cache directory (optional) |
| `NCBI_EMAIL` | Contact email required by NCBI E-utilities |
| `NCBI_API_KEY` | NCBI API key (optional, raises the rate limit) |
| `BRAGGEN_ADAPTER` | Path to the LoRA adapter used by `configs/paper.yaml` |
| `BRAGGEN_PY` | Python interpreter used by the Slurm scripts |
| `BRAGGEN_MODULES` | Environment modules to load in Slurm jobs (optional) |
| `SBATCH_ACCOUNT`, `SBATCH_PARTITION`, `SBATCH_GRES`, `SBATCH_CONSTRAINT` | Slurm submission settings |

Pipeline settings are YAML files. Files are merged in the order given, may include other files
with `include:`, and may reference environment variables as `${VAR}` or `${VAR:-default}`.
Individual values can be overridden on the command line with `--set section.key=value`.

## Usage

### Local

```bash
set -a; . ./.env; set +a
python scripts/run_batch.py --out runs/paper --config configs/paper.yaml --sample 100
```

From Python:

```python
from braggen.config import load_config
from braggen.pipeline import BRAGgen

system = BRAGgen(load_config(["configs/paper.yaml"]))
result = system.answer("How much protein should I eat after a sleeve gastrectomy?")
print(result["answer"])
```

### Slurm

`slurm/submit.sh` loads `.env` and passes the remaining arguments to `sbatch`:

```bash
# 1. TFAMS statistics (once per model and adapter)
slurm/submit.sh slurm/build_fisher.sbatch configs/paper.yaml runs/fisher

# 2. Percentile calibration on held-out questions
slurm/submit.sh slurm/calibrate.sbatch runs/calib --config configs/paper.yaml \
    --sample 80 --exclude-ids-file runs/eval/sampled_ids.txt

# 3. Inference with the full published configuration
slurm/submit.sh slurm/run_batch.sbatch runs/paper --config configs/paper.yaml
```

Re-submitting the same command resumes from the existing `results.jsonl`.

### Other base models

```bash
slurm/submit.sh slurm/run_batch.sbatch runs/qwen_full --config configs/full.yaml \
    --config configs/models/qwen2.5-7b.yaml
```

Without a LoRA adapter, TFAMS requires a base-model parameter subset to track; see
`configs/models/README.md`.

## Reproducing the paper experiments

| Experiment | Arguments |
|---|---|
| Zero-shot (Table 1) | `--config configs/ablation/zero_shot.yaml` |
| Context-prompted | `--config configs/ablation/zero_shot.yaml --context-col context` |
| Fine-tuned | `--config configs/ablation/zero_shot.yaml --set model.adapter=<adapter dir>` |
| Ablations (Table 4) | `configs/ablation/1_cache.yaml` … `5_tfams.yaml`, each adding one module to the previous |
| Full bRAGgen | `--config configs/paper.yaml` |
| Expert-evaluation subset | add `--ids-file <file with row ids>` |

`1_cache.yaml` disables retrieval and therefore requires a populated cache:
`--set cache.dir=runs/<previous run>/cache --set cache.persist=false`.

## Outputs

Each run directory contains:

| File | Content |
|---|---|
| `results.jsonl` | One record per question: answer, fused evidence and salience scores, all candidate samples with NLLs and constraint violations, uncertainty metrics, TFAMS signal, per-stage timings |
| `summary.csv` | One row per question with the main metrics |
| `config.yaml` | Resolved configuration and its fingerprint |
| `anchors.jsonl` | Logged high-confidence interactions |
| `cache/` | Persisted semantic cache |
| `run.log`, `errors.jsonl` | Logs |

## Implementation details

**TFAMS snapshots.** `scripts/build_fisher.py` builds Fisher snapshots from three temporal anchors:

* `pubmed`: retrieved abstracts bucketed by publication period, one checkpoint `t_k` per bucket;
* `interactions`: high-confidence, violation-free interactions from `anchors.jsonl`, bucketed by time;
* `corpus`: reference text (e.g. guidelines as `.txt`) representing the pretrained prior.

`build_fisher.py stats` combines the snapshots into `stability.pt`.

**Query stability.** The stability of a query is the Fisher-weighted mean stability of the
parameters it engages, `s(q) = Σ_j g_j² Ŝ_j / Σ_j g_j²`, where `g = ∇θ NLL(q)` and `Ŝ_j` is the
rank percentile of `S_j`. This requires one backward pass and does not update weights. Queries
with `s ≥ τ` (τ = 0.55) are treated as stable (temperature ×0.6, λ ×2, strict reranking); all
others are volatile (external retrieval forced, context budget ×1.5). By default the LoRA
parameters are tracked (`tfams.param_pattern: lora_`).

**Volatile-subspace updates.** `tfams.online_update` (disabled by default) restricts parameter
updates to the volatile subspace with an EWC penalty weighted by `lambda_ewc`.

**Fusion initialisation.** The relation weights `α_r` are initialised to 0.5 and the projections
to identity (`fusion.proj_init`), so the fusion layer is active from the start. Nodes without
neighbours for a relation receive a zero message.

**Embedder.** Query and document embeddings use `FremyCompany/BioLORD-2023`, a biomedical sentence
embedding model trained for semantic similarity.

**Semantic cache.** Entries store the selected evidence documents individually with their PMIDs
and dates; a cache hit expands back into those documents before fusion. Matching uses
query–query similarity. The usage frequency `f_u` is normalised by the maximum use count, and the
decay constant β defaults to 168 h.

**Deferral to retrieval.** When the context comes only from the cache and the safe score is below
`uncertainty.safe_threshold`, the system retrieves external evidence and regenerates once.

**Percentile calibration.** The safe score and the TFAMS stability signal are mapped to
percentiles of their distributions on held-out calibration questions (`calibration_path`,
`braggen/calibration.py`), and the thresholds are expressed as percentiles: deferral below 0.3,
cache and anchor admission at or above 0.7, TFAMS stable at or above 0.55. Safe scores are
calibrated separately for stable and volatile queries, since the two modes sample at different
temperatures. `slurm/calibrate.sbatch` runs two passes: an uncalibrated pass for the TFAMS
distribution, then a pass with calibrated modes for the per-mode safe-score distributions.

**Source exclusion.** For questions derived from PubMed articles, the source article is excluded
from retrieval (`retrieval.exclude_source_pmid`).

## Citation

```bibtex
@article{atri2026braggen,
  title   = {A Temporally Anchored Retrieval-Augmented Generation Framework for Metabolic and
             Bariatric Surgery Patient Education: An {IFSO} Artificial Intelligence Task Force
             Multinational Validation Study},
  author  = {Atri, Yash Kumar and Hartvigsen, Tom and Lee, Yung and Okrainec, Allan and
             Kermansaravi, Mohammad and Shahabi, Shahab and Leite, Silvia and O'Kane, Mary and
             Cohen, Ricardo and Shin, Thomas H.},
  journal = {Obesity Surgery},
  volume  = {36},
  pages   = {3188--3198},
  year    = {2026},
  doi     = {10.1007/s11695-026-08746-7}
}
```
