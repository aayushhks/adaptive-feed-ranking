import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((ROOT/"benchmarks"/name).read_text())


class ProvenanceTests(unittest.TestCase):
    def test_vendored_files_match_original_git_blobs(self):
        source=json.loads((ROOT/"feedstack/manifest.json").read_text())
        for path,expected in source["files"].items():
            body=(ROOT/"feedstack"/path).read_bytes()
            self.assertEqual(hashlib.sha1(f"blob {len(body)}\0".encode()+body).hexdigest(),expected,path)

    def test_evidence_agrees_across_runs_and_sources(self):
        old=read("sequence-study.json")
        new=read("combined.json")
        http=read("combined-http.json")
        outcomes=read("combined-outcomes.json")
        self.assertEqual(new["test"]["policies"]["itemcf"]["ndcg20"],old["test"]["ndcg20"]["itemcf"])
        self.assertEqual(new["test"]["scored"],old["test"]["scored"])
        self.assertEqual(new["sequence_snapshot_sha256"],old["reload"]["sha256"])
        self.assertEqual(new["tower_snapshot_sha256"],outcomes["tower_snapshot_sha256"])
        self.assertLess(outcomes["feature_cutoff_ms"],outcomes["training_label_start_ms"])
        self.assertLess(outcomes["calibration_end_ms"],outcomes["test_window_ms"][0])
        self.assertEqual(http["exact_top20_lists"],len(http["profiles"])*(http["known_users"]+http["unknown_users"]))
        self.assertEqual(http["combined_report_sha256"],hashlib.sha256((ROOT/"benchmarks/combined.json").read_bytes()).hexdigest())
        for name,want in (new["source_sha256"]|{"feedrank/combined_service.py":http["service_sha256"],
                                              "feedrank/combined_outcomes.py":outcomes["source_sha256"]}).items():
            # The reports were measured before the package was renamed to feedstack; undo the
            # rename so the check still proves these are the exact sources that produced them.
            body=(ROOT/name).read_bytes().replace(b"feedstack",b"kuaiflow").replace(b"Feedstack",b"KuaiFlow")
            self.assertEqual(hashlib.sha256(body).hexdigest(),want,name)


@unittest.skipUnless(all(importlib.util.find_spec(i) for i in ("feedstack","torch","faiss")),"optional combined dependencies")
class CombinedTests(unittest.TestCase):
    def test_shortlist_merge_is_stable_and_budgeted(self):
        from feedrank.combined import fuse
        self.assertEqual(fuse([10,20,30],[10,50,60],4),[10,20,50,30])
        self.assertEqual(fuse([],[7,8,9],2),[7,8])

    def test_api_rejects_invalid_ids_limits_and_profiles(self):
        from feedrank.combined_service import Endpoint
        with self.assertRaises(ValueError): Endpoint(None,"fake")
        ep=Endpoint(None,"itemcf")
        for users,k in (([-1],5),([True],5),([2**63],1),([],1),([1],0),([1],21)):
            with self.assertRaises(ValueError): ep.recommend(users,k)

    def test_frozen_features_keep_repeats_and_unknowns_separate(self):
        from feedrank.combined_outcomes import Features
        f=Features(pd.DataFrame({"user_id":[4,4,4],"video_id":[9,8,9],"is_click":[1,1,1]}))
        _,_,h=f.encode([4,999],[8,999])
        self.assertEqual(h[0,-3:].tolist(),[2,3,2])
        self.assertFalse(h[1].any())
