# Adaptive Feed Ranking

**Project maintainer:** [Aayush Kumar](https://github.com/aayushhks)

What should occupy the first 20 slots of a video feed? I built this project to test that decision end to end on [KuaiRand-Pure](https://kuairand.com/). I integrated two ways to find candidate videos, compared how well five policies ranked them under the same 100-video limit, and checked that the serving API returned the same lists as the offline experiment. The TypeScript dashboard shows why the simplest method is still the default.

### Combined system: retrieval to final feed

The combined profile trains the two-tower model from Feedstack and searches its embeddings with FAISS. It mixes those candidates with item-to-item suggestions, scores them with this project’s recent-click model, and optionally uses Feedstack’s reranker to reduce repeated creators and topics. A separate offline experiment checks probability estimates for clicks, likes, and long views on ordinary and randomized impressions. [Reproduce the results or run the service](docs/combined.md)

| Policy | Candidate recall@100 | Click NDCG@20 | Tag diversity@20 |
| --- | ---: | ---: | ---: |
| Item-to-item | 27.23% | **0.05653** | 0.8043 |
| Two-tower / FAISS | 6.15% | 0.00933 | 0.9240 |
| Interleaved sources | 20.51% | 0.04089 | 0.8813 |
| Interleaved + recent-click model | 20.51% | 0.04223 | 0.8099 |
| Interleaved + recent-click model + diversity | 20.51% | 0.04138 | 0.8737 |

**Decision:** keep item-to-item as the default; expose the full pipeline as an experimental profile. With the same 100 slots, mixing retrieval sources recovered **1,063** relevant viewer–video pairs that item-to-item missed but displaced **5,618** it had found. Applying the diversity step to the same sequence-ranked list increased tag variety while slightly reducing click ranking quality. **23,199** held-out requests; **18,615** users with an eligible click. These are offline observations, not live engagement changes. [Full study](benchmarks/combined.json) · [Multi-task and calibration evidence](benchmarks/combined-outcomes.json) · [API replay](benchmarks/combined-http.json)

**Decision: keep item-to-item for this workload.** Its held-out NDCG@20 was **0.05653**, versus **0.03992** for a neural model that sees the last 12 positive interactions in order. Giving the neural model individual past clicks helped versus using aggregate features alone. Keeping their order, however, showed **no clear additional gain**, even for viewers with 20+ distinct prior positives.

### The sequence experiment

All policies use the same shortlist (up to 100 videos) for each of **23,199** held-out requests; **18,615** viewers had a qualifying positive. The neural variants used the same architecture, training pairs and seed. Only the history input changed.

| Final ordering | Test NDCG@20 ↑ | What it tests |
| --- | ---: | --- |
| Item-to-item | **0.05653** | Use the retrieval order unchanged |
| Pairwise MLP, aggregate features | 0.03535 | No individual historical items |
| Pairwise MLP, unordered history | 0.03948 | Same recent items and similarities, no chronological order |
| Pairwise MLP, ordered history | 0.03992 | Candidate similarity to each recent click, newest first |
| Validation-selected router | **0.05653** | No history band cleared the threshold to replace item-to-item |

Ordered minus unordered was **+0.00044** NDCG@20 (paired 95% interval **−0.00036 to +0.00129**). In the 20+ band, the difference was **+0.00090** (**−0.00028 to +0.00217**; 8,525 scored viewers). By contrast, ordered minus aggregate-only was **+0.00457** (**+0.00339 to +0.00580**) overall. These are absolute offline differences, not CTR lifts.

The original shortlist recovered **27.23%** of eligible positives on average. Even perfect ordering of these candidates would score only **0.32984** NDCG@20. That motivated the second retrieval source tested above.

**Serving check:** 180/180 top-20 lists survived model reload; separately, **195/195** HTTP responses matched direct inference, including an unknown-user fallback. Router p95 was **1.18 ms** in the single-client loopback replay. It is not a production latency claim. [Sequence experiment](benchmarks/sequence-study.json) · [HTTP replay](benchmarks/sequence-http.json)

### Original benchmark: five-feature MLP

| Policy | Test NDCG@20 ↑ | Local p50 (ms) | Local p95 (ms) |
| --- | ---: | ---: | ---: |
| Popularity | 0.04200 | not timed | not timed |
| Item-to-item | 0.05653 | 0.459 | 0.709 |
| Neural reranker | 0.03033 | 0.676 | 0.989 |
| Adaptive router | 0.05653 | 0.461 | 0.705 |

One offline run on December 1, 2026: **1,141,112 training impressions**, **23,199 test users** timed per policy (except popularity), and **18,615** with an eligible held-out positive scored for quality. The neural model is a small MLP over five request-time features; this does not imply neural feed ranking in general underperforms. The tiny timing difference between adaptive and item-to-item is not evidence of a routing speedup.

[Full run JSON](benchmarks/kuairand-pure.json) includes the four validation bands, paired intervals, archive and input hashes, source hashes, dependencies, CPU, and timestamps. Adaptive minus neural: **+0.02620 absolute NDCG@20** (paired user-bootstrap 95% interval **+0.02444 to +0.02806**). Adaptive minus item-to-item: **0.00000**. No live traffic or causal CTR lift was measured.

Data credit: [Gao et al., KuaiRand (CIKM 2022)](https://doi.org/10.1145/3511808.3557624). All root benchmark numbers are from this project's own runs. No logs or checkpoints are bundled.

## Repository layout

- [feedrank/](feedrank/) — dataset splits, ranking models, evaluation, and local inference.
- [tests/](tests/) — regression and reproducibility checks.
- [dashboard/src/](dashboard/src/) — strict TypeScript for the interactive results explorer and runtime report validation. No runtime dependencies.
- [benchmarks/](benchmarks/) — aggregate quality, latency and replay evidence. Input logs and model snapshots stay local.

The two original reports are preserved byte-for-byte; their source hashes refer to the [original benchmark revision](https://github.com/aayushhks/adaptive-feed-ranking/tree/bc128198c7a94863532cdc616dbc5f2a3d6b3ff4). The follow-up records separate source, candidate, and snapshot fingerprints.

## Explore the results

From the repository root, install the TypeScript compiler with Node.js 22+ and build the static dashboard:

```sh
npm ci
npm test
python -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open **http://127.0.0.1:8000/** to compare quality or p50/p95 latency, inspect routing decisions, and download the measured reports. `npm test` builds the site and runs its checks; `npm run typecheck` checks the source without emitting JavaScript, and `npm run build` just builds. The Python command above is an optional local file server. Training, raw logs, snapshots, and Python dependencies are not needed to build or deploy the frontend.

**Vercel:** import this repo and leave Root Directory at the repository root (not `dashboard/`). The checked-in [vercel.json](vercel.json) runs `npm ci --include=dev`, builds with `npm run build`, and publishes only `dist/`. Only allowlisted aggregate reports are copied from `benchmarks/`; the API and user histories are not deployed. If upgrading from the older Python dashboard build locally, rename your old generated `dist/` before the first build; the builder will not delete unfamiliar files.

## Run

Use Python 3.12. Download **KuaiRand-Pure.tar.gz** from the [official dataset record](https://zenodo.org/records/10439422). No manual extraction is needed: the full-benchmark command verifies the pinned archive and reads only the two ordinary-exposure CSVs. It does not use the randomized-exposure log.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m feedrank.benchmark KuaiRand-Pure.tar.gz --output runs/reproduction.json
```

The default evaluates all users. Use `--users 1000` for a shorter ranking and timing sample; training still uses the full period and popularity still covers all users. Each output file is create-only. Quality should be reproducible with the pinned environment; timing depends on hardware and load.

### Reproduce the sequence study and serve recommendations

```sh
python -m feedrank.sequence_benchmark KuaiRand-Pure.tar.gz --output runs/sequence.json --bundle runs/sequence.npz
python -m feedrank.sequence_serving runs/sequence.npz --user 42
python -m feedrank.sequence_api replay runs/sequence.npz --output runs/http-replay.json
python -m feedrank.sequence_api serve runs/sequence.npz --port 8090
# From a second terminal:
curl 'http://127.0.0.1:8090/v1/recommendations?user=42&policy=router'
```

The API loads the numeric model snapshot once. Use `GET /healthz` to check readiness or request the `router`, `itemcf`, or `ordered` policy. It binds only to loopback. The replay compares both the served item IDs in order and the routing decision against direct inference for 64 known users and one unknown user. No per-user data is included in the dashboard or published reports.

**Training protocol.** The first 65% of training impressions build the retrieval index and 32-dimensional item embeddings. The remaining 35% supplies later positives to form 304,362 ranking pairs from 16,587 viewers. The scorer learns to rank a retrieved positive above a sampled alternative; an alternative is not necessarily an observed dislike. The index and embeddings are then refit on the full training log, while the fitted MLP is frozen. The validation gate compares only ordered vs. item-to-item. Test users share candidate lists across policies; the published fingerprints cover each user’s candidate IDs and order.

**Limits.** The paired bootstrap samples users, not training seeds. The history-band intervals are exploratory and not corrected for multiple comparisons. The chronological holdout was inspected in the earlier experiment: this is a controlled follow-up, not independent confirmation on untouched data. No randomized-exposure inference, production load test, or live A/B test was performed.

### Original model: reload for inference

```sh
python -m feedrank.inference build KuaiRand-Pure.tar.gz runs/feed.npz
python -m feedrank.inference rank runs/feed.npz --user 42
```

The build learns only from training/validation, saves the model parameters, training index, and routing decisions as numeric arrays, and checks that reloading reproduces the original top-20 lists for all three policies. The second command loads the snapshot and ranks a user without retraining or opening the dataset. User IDs are anonymized dataset IDs. Keep the snapshot local: it contains training interaction history. This is batch training plus local inference, not a deployed API.

In the [full-data reload check](benchmarks/reload.json), all **195 of 195** ranked lists matched exactly: 64 sampled known users plus one unknown user, each evaluated under all three policies. The compressed snapshot was 2,326,418 bytes.

## Original benchmark design

| Policy | Candidate retrieval | Final ordering |
| --- | --- | --- |
| Item-to-item | Cosine similarity on positive user–item interactions; break ties by training popularity | Similarity score |
| Neural | Same candidates | Small MLP using item popularity, smoothed engagement rates, similarity, and user history size |
| Adaptive | Same candidates | Choose one of the above using the user's training-history band |

The first log supplies training data. To learn the MLP, build features only from an earlier prefix and use later, previously unseen impressions as examples. The inference index is then rebuilt using the complete training period. The popularity script is a separate nonpersonalized control.

Split the second log chronologically into validation and test, keeping timestamp ties together and dropping overlap with training. Choose the neural path in a history band only if at least 40 validation users have a relevant target and the average NDCG@20 gain exceeds 0.002. These defaults are frozen for test. A band that does not meet them uses ItemCF. Users are sampled before checking if they have a target.

Test quality is macro-averaged over users with at least one positive for a training-catalog item not previously clicked. The report keeps the full request count and the scored-user count separate. KuaiRand's click label can also denote valid play, depending on the interface. The paired bootstrap intervals compare the router with both fixed policies, conditional on these fitted models.

Timing covers routing, candidate retrieval, and reranking in one process on one numerical thread, after warmup. The three policies see the same users in shuffled policy order. These are local p50/p95 request times, not HTTP latency, cluster throughput, or live A/B results. Record your machine and Python version when reporting times.
