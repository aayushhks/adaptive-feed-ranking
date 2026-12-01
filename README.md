# Adaptive Feed Ranking

When does a personalized feed benefit from a neural ranker instead of a simpler recommendation model? The goal is to compare the two fixed models with a policy that chooses a model using only information available at request time.

This is a standalone implementation. Start with chronological splits of [KuaiRand-Pure](https://kuairand.com/), keep training and evaluation periods separate, and compare ranking quality and latency on the same users. An offline ranking metric is not live click-through uplift.

Data credit: [Gao et al., KuaiRand (CIKM 2022)](https://doi.org/10.1145/3511808.3557624). No upstream source, model checkpoints, or published performance figures are bundled here.
