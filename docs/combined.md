# Reproduce the combined recommendation system

The default answers one question: what should fill the first 20 slots? The offline study compares five policies under one 100-video retrieval budget; validation chooses the profile with highest average click NDCG@20. The serving CLI checks both model snapshots against that study and uses the validation choice unless explicitly overridden.

| Stage | Implementation | Role |
| --- | --- | --- |
| Candidate retrieval | Adaptive Feed Ranking item-to-item; Feedstack two-tower + FAISS IVF | Compare the sources alone and interleaved 1:1. Filter prior clicks and deduplicate before ranking. |
| History ranking | Adaptive Feed Ranking’s fixed sequence MLP | Score the hybrid shortlist using similarity to the last 12 positive interactions. No retraining on the hybrid candidates. |
| Feed variety | Feedstack author/tag MMR | Optionally select less repetitive videos from the same shortlist, without adding new candidates. |
| Multi-task scoring & calibration | Feedstack DIN/MMoE and Platt calibration, with a new training/evaluation driver | A separate offline experiment compares click and fixed multi-outcome scoring against the history MLP on identical hybrid lists. It is not an API profile. |
| Serving | Combined dispatcher and Feedstack HTTP handler | Serve one selected profile over localhost; replay all five against the offline evaluator. |

## Setup

Use Python 3.12. From the **repository root**, install the original numerical dependencies and optional CPU dependencies for the combined studies. Place the [official archive](https://zenodo.org/records/10439422) locally as `KuaiRand-Pure.tar.gz`. Raw files and generated snapshots contain interaction history; keep them local.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install faiss-cpu==1.13.2 -e ./feedstack
python -m unittest discover -s tests
OMP_NUM_THREADS=1 python -m unittest discover -s feedstack/tests
```

## Train, compare, and serve

```sh
export OMP_NUM_THREADS=1
python -m feedrank.sequence_benchmark KuaiRand-Pure.tar.gz --output runs/sequence.json --bundle runs/sequence.npz
python -m feedrank.combined_retrieval KuaiRand-Pure.tar.gz runs/tower.npz
python -m feedrank.combined_benchmark KuaiRand-Pure.tar.gz runs/tower.npz runs/sequence.npz runs/sequence.json runs/combined.json --users 100000
python -m feedrank.combined_outcomes KuaiRand-Pure.tar.gz runs/tower.npz runs/sequence.npz runs/sequence.json runs/outcomes.json
python -m feedrank.combined_service replay KuaiRand-Pure.tar.gz runs/tower.npz runs/sequence.npz runs/sequence.json runs/combined.json --output runs/replay.json
python -m feedrank.combined_service serve KuaiRand-Pure.tar.gz runs/tower.npz runs/sequence.npz runs/sequence.json runs/combined.json --profile hybrid_sequence_diverse
# From another terminal:
curl -s http://127.0.0.1:8091/health
curl -s http://127.0.0.1:8091/recommend -H 'Content-Type: application/json' -d '{"user_ids":[42],"k":20}'
```

Omit `--profile` to serve the validation winner. All study outputs and snapshots are create-only. Regenerate missing prerequisites once and pass **your run’s** matching reports and snapshots. The full-cohort run uses a request cap above either cohort's size; the preliminary matched sample uses `--users 3000`. Neither is a fresh independent dataset.

## Reading the results

- [Full-cohort comparison](../benchmarks/combined.json) and [initial 3,000-request sample](../benchmarks/combined-sample.json). The two-tower model was actually trained on the full chronological training log, CPU-only, with ID embeddings and strictly prior histories, three epochs, 32 dimensions; it is **not** Feedstack’s feature-rich ten-epoch configuration. FAISS uses 64 partitions and probes 12. Tag diversity is the mean pairwise tag dissimilarity across each list; higher means less repetition, not greater satisfaction.
- [Multi-task report](../benchmarks/combined-outcomes.json). The lighter three-head DIN/MMoE predicts click, like and long view. Histories and ID vocabularies are fixed at the end of the feature prefix. Training uses 96,000 sampled later ordinary impressions; calibration fits on separate ordinary validation impressions. Probability metrics compare unchanged model outputs before/after calibration on 24,000 later ordinary and 24,000 time-aligned randomized impressions. Neither random-test labels nor aggregate future statistics enter training. This is not causal impact. The ranking sub-study evaluates 1,000 matched requests; outcome-specific eligible-user counts differ. Utility weights (0.5/0.2/0.3) are fixed illustrative preferences.
- [HTTP replay](../benchmarks/combined-http.json). Five batch requests, each with 16 known users and one unknown user, produce 85 comparable top-20 lists. This checks IDs and ordering, not production throughput.

For the complete original DeepFM, DIN, ten-objective MMoE, exposure audit, and diversity experiments, use the [Feedstack source and protocols](../feedstack/README.md) from its own directory. Its published results are not reproduced merely by importing the source. The root reports use only the configurations described above.
