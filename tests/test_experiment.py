"""Synthetic integration test; never use these scores as portfolio results."""
import json
import tempfile
import unittest
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from feedrank.experiment import run, band, BANDS, learn_rule
from feedrank.feeds import STANDARD, read_standard


def fixture(root):
    rng = np.random.default_rng(91)
    for i, n in enumerate((1800, 800)):
        u = rng.integers(0, 30, n)
        v = rng.integers(0, 100, n)
        y = rng.random(n) < np.where(u%5 == v%5, .75, .1)
        pd.DataFrame({"user_id":u,"video_id":v,"time_ms":np.arange(n)+i*2000,
                      "is_rand":0,"is_click":y.astype(int)}).to_csv(root / STANDARD[i],index=False)


class Smoke(unittest.TestCase):
    def test_frozen_policy_and_shared_cohort(self):
        with tempfile.TemporaryDirectory() as d:
            fixture(Path(d))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                report = run(d, limit=12, budget=30, support=40)
            json.dumps(report, allow_nan=False)
            test = report["test"]
            self.assertEqual(test["requests_per_policy"],12)
            self.assertGreater(test["scored_users"],0)
            self.assertEqual(test["adaptive_neural_requests"],0)
            self.assertEqual(test["metrics"]["itemcf"]["ndcg20"], test["metrics"]["adaptive"]["ndcg20"])
            self.assertEqual(test["adaptive_minus"]["itemcf"]["paired_user_ci95"],[0.,0.])
            self.assertGreater(test["metrics"]["neural"]["p95_ms"],0)

    def test_random_exposures_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            fixture(root)
            f=root/STANDARD[1]
            df=pd.read_csv(f)
            df.loc[0,"is_rand"]=1
            df.to_csv(f,index=False)
            with self.assertRaisesRegex(ValueError,"ordinary-exposure"):
                read_standard(root)

    def test_routing_boundaries(self):
        self.assertEqual([band(n) for n in [0,1,5,20]],list(BANDS))

    def test_routing_can_select_the_challenger(self):
        class Predictable:
            def state(self,u):
                return [1] * (u * 5), .2
            def rank(self,u,k,neural=None):
                return [9] if (neural is not None) == (u == 0) else [8]
        index = Predictable()
        rule = learn_rule(index, object(), [0,1], {0:{9},1:{9}}, 20, 1, .002)
        self.assertTrue(rule["0"]["use_neural"])
        self.assertFalse(rule["5-19"]["use_neural"])
        self.assertFalse(rule["20+"]["use_neural"])
