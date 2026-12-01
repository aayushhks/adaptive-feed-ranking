"""Guard chronology, identical candidates, order controls, gate decisions and replay."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from feedrank.experiment import BANDS
from feedrank.feeds import periods, read_standard
from feedrank.sequence import BASE, BUDGET, WINDOW, PairNet, SequenceContext, ablate
from feedrank.sequence_benchmark import choose, paired, run
from feedrank.sequence_serving import load_bundle, recommend
from tests.test_experiment import fixture


class SequenceChecks(unittest.TestCase):
    def test_order_ablation_preserves_negative_similarities_mask_and_candidates(self):
        x = np.zeros((2,BASE + WINDOW*2),dtype="f")
        x[:,:BASE] = np.arange(BASE)
        x[:,BASE:BASE+3] = [[-.6,.3,.1],[.1,-.6,.3]]
        x[:,BASE+WINDOW:BASE+WINDOW+3] = 1
        unordered = ablate(x,"unordered")
        np.testing.assert_array_equal(unordered[0],unordered[1])
        np.testing.assert_allclose(unordered[0,BASE:BASE+3],[.3,.1,-.6])
        np.testing.assert_array_equal(x[:,:BASE],ablate(x,"aggregate")[:,:BASE])
        self.assertFalse(ablate(x,"aggregate")[:,BASE:].any())
        self.assertFalse(np.array_equal(ablate(x,"ordered")[0],ablate(x,"ordered")[1]))

    def test_histories_use_only_prefix_positives_keep_repeats_and_handle_cold_users(self):
        df = pd.DataFrame({"user_id":[0,1,0,0,1,0,0],"video_id":[1,2,0,0,1,2,3],
                           "time_ms":[1,2,3,4,5,6,7],"is_click":[1,1,1,1,1,0,1]})
        ctx=SequenceContext(df.iloc[:6])
        hist=ctx.recent[ctx.index.uid[0]]
        self.assertEqual(ctx.index.items[hist[hist>=0]].tolist(),[0,0,1])
        self.assertNotIn(3,ctx.index.vid)
        cand,strength=ctx.index.candidates(99,BUDGET)
        self.assertFalse(ctx.features(99,cand,strength)[:,BASE:].any())

    def test_pairwise_net_learns_positive_order_with_deterministic_seed(self):
        rng = np.random.default_rng(21)
        pos,neg = [rng.normal(size=(2048,6)).astype("f") for _ in range(2)]
        pos[:,0]+=2; neg[:,0]-=2
        a,b=[PairNet.fit(pos,neg) for _ in range(2)]
        check_pos,check_neg = [rng.normal(size=(512,6)).astype("f") for _ in range(2)]
        check_pos[:,0]+=2; check_neg[:,0]-=2
        self.assertGreater((a.scores(check_pos)>a.scores(check_neg)).mean(),.93)
        np.testing.assert_array_equal(a.scores(pos),b.scores(pos))

    def test_validation_gate_requires_support_and_strict_margin(self):
        rows=np.zeros((81,4))
        rows[:40,-1]=.01
        rows[40:80,-1]=.001
        rows[-1,-1]=1
        rules=choose(rows,np.array(["0"]*40+["1-4"]*40+["20+"]))
        self.assertEqual([rules[g]["use_ordered"] for g in BANDS],[True,False,False,False])
        self.assertEqual(paired(np.zeros(9),37),{"delta":0.,"ci95":[0.,0.]})

    def test_joint_experiment_retrieval_oracle_and_bundle(self):
        with tempfile.TemporaryDirectory() as d, threadpool_limits(limits=1):
            p=Path(d); fixture(p)
            out=p/"standalone.npz"
            report=run(d,out)
            t=report["test"]; v=report["validation"]; split=report["split"]
            self.assertLess(split["feature_prefix_end_ms"],split["label_period_start_ms"])
            self.assertLess(split["train_end_ms"],split["validation_start_ms"])
            self.assertLess(split["validation_end_ms"],split["test_start_ms"])
            self.assertGreaterEqual(t["oracle_ndcg20"]+1e-12,max(t["ndcg20"].values()))
            self.assertEqual(t["scored"],sum(sub["scored"] for sub in t["history_bands"].values()))
            self.assertEqual(v["scored"],sum(sub["users"] for sub in report["frozen_rule"].values()))
            self.assertEqual(t["routed_requests"],0)  # toy cohort below minimum support
            self.assertEqual(report["reload"]["exact_lists"],report["reload"]["users"]*3)
            bundle=load_bundle(out)
            frame,_,_,_=periods(*read_standard(p))
            ctx=SequenceContext(frame)
            for u in (0,999):
                pool,_=ctx.index.candidates(u,BUDGET)
                original=ctx.index.rank(u,BUDGET)
                self.assertEqual(ctx.index.items[pool[:20]].tolist(),original)
                self.assertEqual(recommend(bundle,u,"itemcf")["videos"],original)
                served=recommend(bundle,u,"ordered")["videos"]
                self.assertEqual(len(served),len(set(served)))
                self.assertTrue(set(served)<=set(ctx.index.items[pool]))
