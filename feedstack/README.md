# Feedstack

Feedstack is a reproducible, multi-stage short-video recommendation system built
on the KuaiRand dataset. It covers implicit-feedback baselines, two-tower
retrieval with FAISS, multi-task ranking, an exposure calibration audit,
diversity-aware reranking, and a local recommendation API. ItemCF remains the
strongest measured click-ranking baseline; the full neural path is also runnable.

The [project report](docs/final_report.md) consolidates the architecture,
experimental findings, serving verification, limitations, and next steps.

## Why this project

Feedstack is organized around the components and evaluation questions of a
production recommender:

1. candidate retrieval;
2. multi-objective ranking;
3. diversity-aware reranking;
4. robustness under a different exposure policy.

## Features

- Strict chronological train/validation/test split.
- Popularity, ItemCF, and BPR (matrix factorization implemented from scratch in NumPy).
- Feature- and history-aware two-tower retrieval.
- Exact and FAISS approximate-nearest-neighbor retrieval evaluation.
- DeepFM, DIN, DeepFM + MMoE, and DIN + MMoE ranking over fixed retrieved candidates,
  with eight action targets, watch time, and completion.
- Frozen-model probability calibration, reliability diagrams, exposure diagnostics,
  and paired user-bootstrap intervals on standard and randomized test impressions.
- Recall@K, HitRate@K, NDCG@K, and catalog coverage.
- Explicit novel-item, warm-start evaluation rather than mixing in impossible
  cold-start targets.
- Validation-selected author/tag MMR reranking with measured relevance costs.
- Local HTTP serving for ItemCF and hybrid retrieval → DIN attention → MMR,
  with verified artifacts, request validation, and exact offline/HTTP replay.
- Deterministic toy demo and unit tests.

## Repository layout

```text
configs/                 Experiment configuration
data/raw/                Downloaded KuaiRand-Pure files (not tracked)
data/processed/          Chronological data splits (not tracked)
artifacts/               Benchmark results (not tracked)
src/feedstack/            Data, models, metrics, and CLI
tests/                   Unit and smoke tests
```

## Setup

Create a Python 3.10+ environment and install the package. The FAISS extra is
only needed for approximate-nearest-neighbor retrieval.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[faiss]"
```

Run the synthetic end-to-end demo and the test suite:

```bash
feedstack demo
python -m unittest discover -s tests -v
```

Download and verify KuaiRand-Pure from the dataset's official Zenodo record,
then prepare the strict chronological splits:

```bash
feedstack download --config configs/week1.yaml
feedstack prepare --config configs/week1.yaml
```

## Pipeline

### Baselines

The evaluation pipeline compares three implicit-feedback baselines.
[Implementation notes](docs/week1.md) · [Results](docs/week1_results.md)

All models are evaluated at \(K=20\) on 5,000 users. The evaluation uses novel warm-start positives and a training catalog containing 7,538 videos. Users with no positive training interactions are retained and reported separately as the `zero_positive` group. Higher values are better for every metric.

|   Split    | Model      | Recall@20 ↑ | HitRate@20 ↑ | NDCG@20 ↑ | Coverage@20 ↑ | Unique Items |
| :--------: | :--------- | ----------: | -----------: | --------: | ------------: | -----------: |
| Validation | Popularity |       7.95% |       20.18% |     4.45% |         0.56% |           42 |
| Validation | BPR        |      10.19% |       25.78% |     5.78% |        16.26% |        1,226 |
| Validation | **ItemCF** |  **11.58%** |   **28.26%** | **6.76%** |    **47.05%** |    **3,547** |
|    Test    | Popularity |       7.20% |       20.02% |     4.15% |         0.53% |           40 |
|    Test    | BPR        |       9.99% |       25.52% |     5.45% |        18.16% |        1,369 |
|    Test    | **ItemCF** |  **10.78%** |   **27.78%** | **6.14%** |    **45.52%** |    **3,431** |

- ItemCF performs best across all ranking and coverage metrics. On the test set
  it improves Recall@20 by 49.7% and HitRate@20 by 38.8% over popularity.
- BPR consistently improves over popularity but remains behind ItemCF under the
  initial untuned configuration.
- Popularity recommends only 40 distinct test items, while ItemCF reaches 3,431.
- Validation and test results are similar, suggesting the comparison is stable
  across the two future time periods.

```bash
feedstack benchmark --config configs/week1.yaml
feedstack benchmark --config configs/week1.yaml --models popularity itemcf
```

Results are written to `artifacts/week1_results.json` and `artifacts/week1_results.csv`.

### Two-tower retrieval and FAISS

A learned two-tower model replaces hand-designed retrieval scores under the same
chronological warm-start protocol, then exact retrieval is compared with FAISS
Flat, IVF, and HNSW indexes.
[Implementation notes](docs/week2.md) · [Results](docs/week2_results.md)

```bash
feedstack retrieval --config configs/week2_faiss_ivf.yaml --mode faiss
OMP_NUM_THREADS=1 feedstack retrieval \
  --config configs/week2_feature_history.yaml --mode tradeoff
```

The trade-off run trains the model once, reuses it for every backend, and writes
`artifacts/faiss_tradeoff_analysis.json` and `artifacts/faiss_tradeoff_comparison.csv`.
Besides downstream Recall/NDCG, it measures ANN fidelity against exact retrieval:
candidate Recall@K, rank-sensitive candidate NDCG@K, final-list overlap after
filtering, and complete ordered-list match rate. The selected IVF-100/10
configuration recovers 86.49% of exact top-100 candidates while making candidate
search about 2.8x faster.

The selected run persists its ordered candidate lists to
`data/processed/candidates/week2_feature_history_faiss_ivf_top100.csv.gz`
(declared by `data.candidates_path`). Each row contains the split, user ID,
video ID, and one-based retrieval rank. This file is the retrieval-to-ranking
handoff; the ranker learns its own score rather than taking the retrieval score
as an input feature.

Latency uses one warmup followed by five measured runs and reports median and
p95 at three boundaries for every backend:

- `search`: precomputed user embeddings through candidate search;
- `pipeline`: candidate search plus seen-item filtering and fallback;
- `end_to_end`: user embedding generation through search and post-processing.

Index construction is reported separately as an offline operation. Set
`latency_warmup_runs` and `latency_measured_runs` under `evaluation` to change
the benchmark, and keep `OMP_NUM_THREADS` fixed when comparing runs.

### Ranking: DeepFM, DIN, and MMoE

The ranking stage scores and reorders the fixed top-100 retrieved candidates
with DeepFM, DIN, DeepFM + MMoE, or DIN + MMoE. It preserves candidate
membership: it improves the order of the 100 retrieved videos but cannot recover
a video the retriever missed. [Results](docs/week3_results.md)

- **DeepFM** optimizes its linear, FM, and deep branches jointly with one binary
  click loss. It reached 0.7195 test click AUC and, over the fixed candidates,
  improved test NDCG@20 by 19.2% and HitRate@20 by 40.2%, while reducing
  Coverage@20 from 84.1% to 38.7%. [Guide](docs/week3_deepfm.md)
- **DeepFM + MMoE** jointly learns click, like, follow, comment, forward,
  long-view, profile-entry, hate, watch-time, and completion heads, then applies
  an explicit configurable utility policy. [Guide](docs/week3_mmoe.md)
- **DIN** attends over the latest 30 strictly prior training clicks; **DIN + MMoE**
  feeds the same attended history into the ten-task expert network. Histories are
  frozen at the training cutoff for validation, test, and candidate scoring.
  [Guide](docs/week3_din.md)

In the seed-2026 comparison, DIN reaches test click AUC **0.7233** and NDCG@20
**2.015%**, versus DeepFM's 0.7195 and 1.687%. DIN + MMoE raises composite
NDCG@20 from **1.799% to 1.862%** over DeepFM + MMoE. DIN leads NDCG@20 on both
validation and test; the multi-task models retain broader objectives and higher
catalog coverage. These are single-seed offline results.

```bash
OMP_NUM_THREADS=1 feedstack deepfm --config configs/week3_deepfm.yaml
OMP_NUM_THREADS=1 feedstack mmoe --config configs/week3_mmoe.yaml
OMP_NUM_THREADS=1 feedstack din --config configs/week3_din.yaml
OMP_NUM_THREADS=1 feedstack din-mmoe --config configs/week3_din_mmoe.yaml
make week3-comparison
make week3-figures
```

Collection is deliberately absent: KuaiRand-Pure has no per-impression
collection label, and its month-aggregated collection statistics are not safe
training targets or request-time features.

CLI modes are explicit: `standard` rejects configurations containing `faiss`,
`faiss` requires a non-empty `faiss` block, and `tradeoff` uses its own fixed
index matrix and therefore rejects a single-index `faiss` block.

### Exposure robustness and calibration

The four ranking models are frozen and their probabilities are compared on
standard and randomized future impressions. One Platt map is fit on the
standard validation period and another on earlier randomized impressions; both
are evaluated on later, time-aligned final cohorts. Random labels adapt only the
calibration map; model weights, feature encoders, and histories stay fixed.

The audit reports click discrimination, log loss, Brier score, ECE, reliability
diagrams, eight binary MMoE heads, shared-scenario sensitivity, exposure mix,
and paired user-bootstrap intervals. It measures probability quality rather than
ranking lift or off-policy value.
[Implementation notes](docs/week4.md) · [Results](docs/week4_results.md)

```bash
OMP_NUM_THREADS=1 make week4
make week4-report
```

The first command scores the saved checkpoints and runs the full audit; the
second rebuilds the report and figures from `artifacts/week4_results.json`.

### Diversity reranking and local service

[Operations guide](docs/week5.md) · [Results](docs/week5_results.md)

```bash
make week5
OMP_NUM_THREADS=1 .venv/bin/python -m feedstack.serving --profile itemcf
```

The default preserves ItemCF ordering. To exercise the full neural pipeline, run
`python -m feedstack.serving --profile hybrid_din --diversity --port 8001`.
Diversity reranking is opt-in: its selected ItemCF setting improves tag diversity
but exceeds the relevance-loss budget on confirmation and test. Frozen choices
remain recorded; no test-based retuning is presented as validation selection.

## Further experiments

- **History pooling:** a three-seed single-task DIN comparison
  ([protocol](docs/pooling_ablation.md), [results](docs/pooling_ablation_results.md)).
  Attention has the highest mean validation NDCG@20, while its test NDCG@20 is
  very close to mean pooling.
- **MMoE pooling and scoring:** mean versus attention pooling, click-only versus
  fixed composite scoring ([protocol](docs/mmoe_pooling_ablation.md),
  [results](docs/mmoe_pooling_ablation_results.md)). The single-task baseline
  leads average click NDCG@20; combining outcomes trades click/long-view ranking
  for like/profile-entry ranking. No utility weights were tuned.
- **Retrieval budget:** 100/200/500 candidates with a frozen mean-pooling ranker
  ([protocol](docs/retrieval_budget.md), [results](docs/retrieval_budget_results.md)).
  Its audit found and fixed same-timestamp history leakage in two-tower training;
  new experiments use strict timestamp exclusion. K=100 is retained, and a
  validation-selected two-tower/ItemCF mixture improves final test NDCG@20 from
  1.924% to 3.253%.
- **Whole-pipeline selection** ([results](docs/pipeline_improvement_results.md)):
  tuning selected ItemCF-only with no neural reranking. It reached test NDCG@20
  6.141%, versus 3.885% for the mixed retrieval order and 3.253% for mixed
  candidates plus the neural ranker, confirmed on reserved validation users.

Run `python -m feedstack.recommend --users 1 2 --k 20` from the repository root
with local artifacts available, or use
`RecommendationPipeline.load("artifacts/pipeline_improvement/selected_pipeline.json").recommend(user_ids)`.
The inference path uses training-only ItemCF, excludes training-clicked items,
and skips unused neural models.

## Evaluation notes

The raw standard-policy files contain a small timestamp overlap at their
boundary. Preprocessing conservatively removes 47 future rows whose timestamps
are not later than the final training timestamp.

The default positive signal is `is_click`. In KuaiRand this represents a click
for the two-column interface and a valid play for the single-column interface.
The randomized-exposure log is excluded from base-model training and epoch
selection; its early post-training portion is used for calibration and its later
portion for final evaluation.

The main benchmark removes training-seen positives from each user's ground truth
and restricts evaluation to items present in the training catalog, measuring
novel-item recommendation in a warm-start setting.

Randomized exposures are used for calibration adaptation and a future
robustness audit. This pipeline does not use logging propensities and makes no
unbiased off-policy evaluation claim. Online deployment and A/B testing are
outside scope.

## Dataset

KuaiRand is released by Gao et al. under CC BY-SA 4.0. This repository does not
redistribute the dataset. Download instructions, field definitions, and citation
information are available from the
[official KuaiRand repository](https://github.com/chongminggao/KuaiRand).
