import tempfile
import unittest
import warnings
from pathlib import Path

from sklearn.exceptions import ConvergenceWarning
from feedrank.experiment import BANDS
from feedrank.feeds import read_standard
from feedrank.inference import load_snapshot, recommend, save_snapshot
from feedrank.models import ItemIndex, fit_neural
from tests.test_experiment import fixture


class Reload(unittest.TestCase):
    def test_exact_top_twenty_after_reload(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            fixture(root)
            train,_=read_standard(root)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",ConvergenceWarning)
                net,_=fit_neural(train)
            index=ItemIndex(train)
            rule={g:{"use_neural": g != "0"} for g in BANDS}
            orig=(index,net,{g:rule[g]["use_neural"] for g in BANDS},50)
            path=root/"model.npz"
            save_snapshot(path,index,net,rule,50)
            restored=load_snapshot(path)
            for u in [0,1,99]:
                for mode in ["itemcf","neural","adaptive"]:
                    self.assertEqual(recommend(orig,u,mode),recommend(restored,u,mode))
            self.assertEqual(recommend(restored,99)["model"],"itemcf")
            with self.assertRaises(FileExistsError):
                save_snapshot(path,index,net,rule,50)
