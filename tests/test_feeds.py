import unittest
import pandas as pd
from feedrank.feeds import cut, periods, histories, truth_for, popularity, dcg20


class Chronology(unittest.TestCase):
    def test_boundary_overlap_and_ties(self):
        train = pd.DataFrame({"time_ms": [1, 2]})
        next_ = pd.DataFrame({"time_ms": [2, 3, 3, 3, 4, 5]})
        _, val, test, removed = periods(train, next_)
        self.assertEqual(removed, 1)
        self.assertLess(val.time_ms.max(), test.time_ms.min())
        with self.assertRaises(ValueError):
            cut(val, .5)

    def test_warm_unseen_ground_truth(self):
        train = pd.DataFrame({"user_id":[1,2,3,4], "video_id":[8,9,7,7], "is_click":[1,1,1,1]})
        future = pd.DataFrame({"user_id":[1,1,1,2], "video_id":[8,9,100,7], "is_click":[1,1,1,0]})
        self.assertEqual(truth_for(future, set(train.video_id), histories(train)), {1:{9}, 2:set()})
        self.assertEqual(popularity(train), [7,8,9])
        self.assertEqual(dcg20([9,7], {9}), 1)
        self.assertEqual(dcg20([8], {9}), 0)


if __name__ == "__main__":
    unittest.main()
