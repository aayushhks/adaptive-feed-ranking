import unittest
import pandas as pd
from feedrank.models import ItemIndex


class CandidateSelection(unittest.TestCase):
    def test_known_and_unknown_users(self):
        frame = pd.DataFrame({"user_id":[1,2,2,3,3,4], "video_id":[10,10,11,10,11,12], "is_click":[1,1,1,1,1,0]})
        idx = ItemIndex(frame)
        self.assertEqual(idx.rank(1,20), [11,12])
        self.assertEqual(idx.rank(99,20), [10,11,12])
        self.assertEqual(idx.rank(2,20), [12])

    def test_repeat_click_not_a_second_neighbour_vote(self):
        frame = pd.DataFrame({"user_id":[1,1,2,2], "video_id":[5,5,5,6], "is_click":[1,1,1,1]})
        idx = ItemIndex(frame)
        self.assertEqual(len(idx.state(1)[0]), 1)
        self.assertEqual(idx.rank(1,1), [6])
