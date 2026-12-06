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


class PublicHealthTest(unittest.TestCase):
    def test_collect_log_keeps_status_and_drops_error_text(self):
        log = {'date': '2026-12-04', 'at': '2026-12-05 05:42', 'wave': 'close', 'next': '2026-12-07', 'ok': 1, 'total': 2,
               'steps': [{'step': '指数日线', 'ok': True, 'sec': 3.1}, {'step': '乐咕估值与宽度', 'ok': False, 'err': "KeyError: 'peSpreadAverage'"}]}
        out = build.collect_public(log)
        self.assertEqual(out['steps'], [{'step': '指数日线', 'ok': True}, {'step': '乐咕估值与宽度', 'ok': False}])
        self.assertEqual((out['ok'], out['total'], out['at']), (1, 2, '2026-12-05 05:42'))
        self.assertNotIn('peSpreadAverage', str(out))

    def test_freshness_counts_trading_days_behind(self):
        D = {'asof': '2026-12-04', 'sent_series': {'d': ['2026-11-30', '2026-12-01', '2026-12-02', '2026-12-03', '2026-12-04']},
             'valuation': {'ebs': {'date': '2026-12-01'}, 'pe': {'date': '2026-12-04'}, 'congestion': None},
             'leverage': {'date': '2026-12-03'}, 'bond': None, 'limit': {'date': '2026-12-04'}, 'etf': {'dates': ['2026-12-03', '2026-12-04']}}
        rows = {r['name']: r for r in build.freshness(D)}
        self.assertEqual(rows['股债利差']['lag'], 3)
        self.assertEqual(rows['融资余额']['lag'], 1)
        self.assertEqual(rows['涨停池']['lag'], 0)
        self.assertEqual(rows['宽基 ETF 份额']['date'], '2026-12-04')
        self.assertNotIn('成交拥挤度', rows)          # 没取到日期的不列
        self.assertNotIn('国债收益率', rows)


class CongestionFillTest(unittest.TestCase):
    def frames(self, n=80, blank=3):
        days = [d.strftime('%Y-%m-%d') for d in pd.bdate_range('2026-06-01', periods=n)]
        own = pd.DataFrame({'date': days, 'share': [0.40 + 0.001 * (i % 7) for i in range(n)]})
        up = pd.DataFrame({'date': days, 'close': 3000.0, 'congestion': own['share'] + 0.008})
        up.loc[up.index[-blank:] if blank else [], ['close', 'congestion']] = float('nan')
        return up, own, days

    def test_blank_upstream_days_are_filled_with_aligned_own_value(self):
        up, own, days = self.frames()
        out = build.congestion_fill(up, own)
        self.assertEqual(out['date'].iloc[-1], days[-1])
        self.assertAlmostEqual(out['congestion'].iloc[-1], own['share'].iloc[-1] + 0.008, places=4)
        self.assertEqual(list(out['own'].iloc[-4:]), [False, True, True, True])

    def test_upstream_value_wins_when_present(self):
        up, own, _ = self.frames(blank=0)
        out = build.congestion_fill(up, own)
        self.assertFalse(out['own'].any())
        self.assertAlmostEqual(out['congestion'].iloc[-1], up['congestion'].iloc[-1])

    def test_no_fill_without_enough_overlap(self):
        up, own, days = self.frames(n=30)
        self.assertEqual(build.congestion_fill(up, own)['date'].iloc[-1], days[-4])   # 重叠期太短，对不齐口径，就停在上游最后一天
        self.assertEqual(build.congestion_fill(up, None)['date'].iloc[-1], days[-4])


if __name__ == '__main__':
    unittest.main()
