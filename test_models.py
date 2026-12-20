"""Regression tests for scoring, eligibility and standalone retrieval."""

import unittest
import numpy as np
import pandas as pd
from common import measure
from ranking.src.rankers.base import normalize
from ranking.src.retrieval.fusion import bounds


class RankingTests(unittest.TestCase):
    def test_denominator_includes_missing_items(self):
        recall, ndcg = measure({1, 3}, [1, 2])
        self.assertAlmostEqual(recall, 0.5)
        self.assertAlmostEqual(ndcg, 1 / (1 + 1 / np.log2(3)))

    def test_position_and_cutoff(self):
        self.assertEqual(measure({10}, list(range(11))), (1, 0))
        self.assertEqual(measure({1}, []), (0, 0))
        self.assertEqual(measure({-17}, [-17]), (1, 1))
        with self.assertRaises(AssertionError):
            measure({1}, [1, 1])

    def test_query_normalization(self):
        edges = bounds(np.array([1, 1, 1, 2, 2]))
        actual = normalize(np.array([2.0, 3.0, 4.0, 100.0, 100.0]), edges)
        np.testing.assert_allclose(actual[3:], 0)
        self.assertAlmostEqual(actual[:3].std(), 1)

    def test_tower_has_no_candidate_dependent_user_encoding(self):
        import torch
        from tower import TwoTower, user_batch

        q = (1, 3, 7, 9, np.array([[7, 0, 10]], dtype="i4"), [], [])
        net = TwoTower().eval()
        with torch.no_grad():
            query = net.encode_users(*user_batch([q]))
            item = torch.tensor(
                [[10, 9, 1, 0, 0, 1, 15, 15], [11, 8, 2, 1, 0, 2, 30, 31]]
            )
            scores = query @ net.encode_items(item).T
            single = query @ net.encode_items(item[:1]).T
            torch.testing.assert_close(scores[:, :1], single)


if __name__ == "__main__":
    unittest.main()
