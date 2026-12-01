# Adaptive Feed Ranking

When does a personalized feed benefit from a neural ranker instead of a simpler recommendation model? The goal is to compare the two fixed models with a policy that chooses a model using only information available at request time.

This is a standalone implementation. Start with chronological splits of [KuaiRand-Pure](https://kuairand.com/), keep training and evaluation periods separate, and compare ranking quality and latency on the same users. An offline ranking metric is not live click-through uplift.

Data credit: [Gao et al., KuaiRand (CIKM 2022)](https://doi.org/10.1145/3511808.3557624). No upstream source, model checkpoints, or published performance figures are bundled here.

## Run

Use Python 3.12. Download **KuaiRand-Pure** from the [official dataset record](https://zenodo.org/records/10439422), verify the archive against the checksum on that page, and extract it under `data/`. The loader searches that directory for the two ordinary-exposure CSVs; it does not use the randomized-exposure log.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python baseline.py data/
python experiment.py data/ --users 1000 --budget 100
```

The last command prints JSON with input hashes, time-overlap exclusions, validation routing choices, and test metrics. To keep a run, redirect its output to a new JSON file. Synthetic tests verify the pipeline; they do not establish performance on KuaiRand. No real-data scores are claimed in this version.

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
