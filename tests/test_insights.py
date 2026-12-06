"""行业象限的历史统计只数落在象限里的样本；财报汇总表里重复的行只算一次。"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import insights


class ForwardStatsTest(unittest.TestCase):
    def test_only_cells_inside_the_mask_are_counted(self):
        idx = ['d1', 'd2', 'd3', 'd4']
        f20 = pd.DataFrame({'甲': [1., -1., 2., np.nan], '乙': [-3., 4., -5., 6.], '丙': [7., 8., 9., 10.]}, index=idx)
        mask = pd.DataFrame({'甲': [True, True, True, True], '乙': [False, True, False, False], '丙': [False] * 4}, index=idx)
        out = insights.fwd_stats(f20, mask, idx)
        self.assertEqual(out['n'], 4)            # 甲 3 个有结果的 + 乙 1 个；甲的空值和象限外的格子都不算
        self.assertEqual(out['win'], 75.0)       # 1、2、4 为正，-1 为负
        self.assertEqual(out['med'], 1.5)

    def test_sampling_rows_and_empty_mask(self):
        idx = ['d1', 'd2', 'd3', 'd4']
        f20 = pd.DataFrame({'甲': [1., -1., 2., 3.]}, index=idx)
        every = pd.DataFrame({'甲': [True] * 4}, index=idx)
        self.assertEqual(insights.fwd_stats(f20, every, ['d1', 'd3'])['n'], 2)
        none = insights.fwd_stats(f20, ~every, idx)
        self.assertEqual((none['n'], none['med'], none['win']), (0, None, None))


class EarningsTest(unittest.TestCase):
    def test_repeated_rows_for_one_sector_are_counted_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            head = 'period,sw1,n,med_yoy,pos,dbl,crash,loss,med_rev,last_ann\n'
            body = ['20260930,全部A股,100,-3.1,48,10,25,26,1.0,2026-10-31', '20260930,甲行业,10,5.0,60,10,5,5,1.0,2026-10-31',
                    '20260930,乙行业,10,-8.0,30,10,30,20,1.0,2026-10-31']
            (tmp / 'earnings_sector.csv').write_text(head + '\n'.join(body + body) + '\n', encoding='utf-8')
            hold = ['20260930,全部A股,100,-0.3,47,1.0', '20260930,甲行业,10,-2.0,30,1.0', '20260930,乙行业,10,3.0,70,1.0']
            (tmp / 'holders_sector.csv').write_text('period,sw1,n,med_chg,up,med_ret\n' + '\n'.join(hold + hold) + '\n', encoding='utf-8')
            old, insights.DATA = insights.DATA, tmp
            try:
                out = insights.earnings([{'name': '甲行业', 'r60': 1.0, 'rs60': 2.0}, {'name': '乙行业', 'r60': -1.0, 'rs60': -2.0}])
            finally:
                insights.DATA = old
        self.assertEqual([r['name'] for r in out['rows']], ['甲行业', '乙行业'])
        self.assertEqual([r['name'] for r in out['holders']['less']], ['甲行业', '乙行业'])
        self.assertEqual([r['name'] for r in out['holders']['more']], ['乙行业', '甲行业'])


if __name__ == '__main__':
    unittest.main()
