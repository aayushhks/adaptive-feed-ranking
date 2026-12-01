# Adaptive Feed Ranking

Should a feed run a neural ranker for every request? This project trains two recommendation models and tests whether a user's prior history is enough to choose between them before serving a feed.

**Finding:** On [KuaiRand-Pure](https://kuairand.com/), the item-to-item model ranked relevant videos higher than this neural reranker in every validation history band. The frozen router consequently sent **0 of 23,199 test requests** to the neural model. On this workload, use item-to-item ranking alone; the router added no quality over that baseline.

### Measured results

| Policy | Test NDCG@20 ↑ | Local p50 (ms) | Local p95 (ms) |
| --- | ---: | ---: | ---: |
| Popularity | 0.04200 | not timed | not timed |
| Item-to-item | 0.05653 | 0.459 | 0.709 |
| Neural reranker | 0.03033 | 0.676 | 0.989 |
| Adaptive router | 0.05653 | 0.461 | 0.705 |

One offline run on December 1, 2026: **1,141,112 training impressions**, **23,199 test users** timed per policy (except popularity), and **18,615** with an eligible held-out positive scored for quality. The neural model is a small MLP over five request-time features; this does not imply neural feed ranking in general underperforms. The tiny timing difference between adaptive and item-to-item is not evidence of a routing speedup.

[Full run JSON](benchmarks/kuairand-pure.json) includes the four validation bands, paired intervals, archive and input hashes, source hashes, dependencies, CPU, and timestamps. Adaptive minus neural: **+0.02620 absolute NDCG@20** (paired user-bootstrap 95% interval **+0.02444 to +0.02806**). Adaptive minus item-to-item: **0.00000**. No live traffic or causal CTR lift was measured.

Data credit: [Gao et al., KuaiRand (CIKM 2022)](https://doi.org/10.1145/3511808.3557624). No upstream source, model checkpoints, or published performance figures are bundled here.

## Repository layout

- [feedrank/](feedrank/) — dataset splits, ranking models, evaluation, and local inference.
- [tests/](tests/) — regression and reproducibility checks.
- [dashboard/src/](dashboard/src/) — strict TypeScript for the interactive results explorer and runtime report validation. No runtime dependencies.
- [benchmarks/](benchmarks/) — the measured run and model reload report. Input logs and model snapshots stay local.

The published reports are preserved byte-for-byte. Their source hashes refer to the [original benchmark revision](https://github.com/aayushhks/adaptive-feed-ranking/tree/bc128198c7a94863532cdc616dbc5f2a3d6b3ff4); new runs record the package paths below.

## Explore the results

From the repository root, install the TypeScript compiler with Node.js 22+ and build the static dashboard:

```sh
npm ci
npm test
python -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open **http://127.0.0.1:8000/** to compare quality or p50/p95 latency, inspect routing decisions, and download the measured reports. `npm test` builds the site and runs its checks; `npm run typecheck` checks the source without emitting JavaScript, and `npm run build` just builds. The Python command above is an optional local file server. Training, raw logs, snapshots, and Python dependencies are not needed to build or deploy the frontend.

**Vercel:** import this repo and leave Root Directory at the repository root (not `dashboard/`). The checked-in [vercel.json](vercel.json) runs `npm ci --include=dev`, builds with `npm run build`, and publishes only `dist/`. The two aggregate JSON reports are copied byte-for-byte from `benchmarks/`. If upgrading from the older Python dashboard build locally, rename your old generated `dist/` before the first build; the builder will not delete unfamiliar files.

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

### Reload for inference

```sh
python -m feedrank.inference build KuaiRand-Pure.tar.gz runs/feed.npz
python -m feedrank.inference rank runs/feed.npz --user 42
```

The build learns only from training/validation, saves the model parameters, training index, and routing decisions as numeric arrays, and checks that reloading reproduces the original top-20 lists for all three policies. The second command loads the snapshot and ranks a user without retraining or opening the dataset. User IDs are anonymized dataset IDs. Keep the snapshot local: it contains training interaction history. This is batch training plus local inference, not a deployed API.

In the [full-data reload check](benchmarks/reload.json), all **195 of 195** ranked lists matched exactly: 64 sampled known users plus one unknown user, each evaluated under all three policies. The compressed snapshot was 2,326,418 bytes.

## What is compared

| Policy | Candidate retrieval | Final ordering |
| --- | --- | --- |
| Item-to-item | Cosine similarity on positive user–item interactions; break ties by training popularity | Similarity score |
| Neural | Same candidates | Small MLP using item popularity, smoothed engagement rates, similarity, and user history size |
| Adaptive | Same candidates | Choose one of the above using the user's training-history band |

The first log supplies training data. To learn the MLP, build features only from an earlier prefix and use later, previously unseen impressions as examples. The inference index is then rebuilt using the complete training period. The popularity script is a separate nonpersonalized control.

Split the second log chronologically into validation and test, keeping timestamp ties together and dropping overlap with training. Choose the neural path in a history band only if at least 40 validation users have a relevant target and the average NDCG@20 gain exceeds 0.002. These defaults are frozen for test. A band that does not meet them uses ItemCF. Users are sampled before checking if they have a target.

Test quality is macro-averaged over users with at least one positive for a training-catalog item not previously clicked. The report keeps the full request count and the scored-user count separate. KuaiRand's click label can also denote valid play, depending on the interface. The paired bootstrap intervals compare the router with both fixed policies, conditional on these fitted models.

Timing covers routing, candidate retrieval, and reranking in one process on one numerical thread, after warmup. The three policies see the same users in shuffled policy order. These are local p50/p95 request times, not HTTP latency, cluster throughput, or live A/B results. Record your machine and Python version when reporting times.
