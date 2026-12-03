"""“历史上类似情形之后”的分档门槛只能用当时已知的数据。"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import build


class KnownExtremeTest(unittest.TestCase):
    def test_threshold_ignores_later_data(self):
        rng = np.random.default_rng(0)
        series = pd.Series(rng.normal(size=400)).cumsum()
        full = build.known_extreme(series, min_periods=50)
        for cut in (120, 250, 399):
            pd.testing.assert_series_equal(build.known_extreme(series.iloc[:cut], min_periods=50), full.iloc[:cut])

    def test_a_later_spike_does_not_unflag_earlier_days(self):
        series = pd.Series([1.] * 9 + [5.] + [1.] * 9 + [100.])
        flags = build.known_extreme(series, q=.9, min_periods=5)
        self.assertTrue(flags.iloc[9])                         # 当时是历史最高
        self.assertTrue(flags.iloc[-1])
        self.assertFalse(flags.iloc[:4].any())                 # 历史不够长的头几天不判
        whole = series >= series.quantile(.9)                  # 全样本门槛被后来的 100 抬高，会把第 10 天漏掉或把平常日子标进来
        self.assertNotEqual(flags.tolist(), whole.tolist())

    def test_base_rate_counts_only_flagged_days_with_an_outcome(self):
        mask = pd.Series([True] * 20 + [False] * 5)
        fwd = pd.Series([.01] * 10 + [-.01] * 8 + [np.nan] * 2 + [.5] * 5)
        out = build.base_rate(mask, fwd)
        self.assertEqual(out['n'], 18)
        self.assertEqual(out['win'], 56.0)


if __name__ == '__main__':
    unittest.main()
