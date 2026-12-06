"""追加写入按主键去重：报告期在旧文件里读成数字、新数据是文字，也要算同一行。"""
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import collect


class AppendRowsTest(unittest.TestCase):
    def test_same_key_replaces_the_old_row_whatever_its_type(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'x.csv'
            first = pd.DataFrame([{'period': '20260930', 'sw1': '甲行业', 'n': 1}, {'period': '20260930', 'sw1': '乙行业', 'n': 2}])
            collect.append_rows(path, first, ['period', 'sw1'])
            again = pd.DataFrame([{'period': '20260930', 'sw1': '甲行业', 'n': 9}])
            out = collect.append_rows(path, again, ['period', 'sw1'])
            self.assertEqual(len(out), 2)
            saved = pd.read_csv(path, dtype={'period': str})
            self.assertEqual(saved.set_index('sw1')['n'].to_dict(), {'甲行业': 9, '乙行业': 2})

    def test_other_periods_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'x.csv'
            collect.append_rows(path, pd.DataFrame([{'period': '20260630', 'sw1': '甲行业', 'n': 1}]), ['period', 'sw1'])
            out = collect.append_rows(path, pd.DataFrame([{'period': '20260930', 'sw1': '甲行业', 'n': 2}]), ['period', 'sw1'])
            self.assertEqual(len(out), 2)


class EbsFallbackTest(unittest.TestCase):
    def test_missing_average_column_no_longer_fails(self):
        rows = [{'date': '2026-12-01', 'close': 4082.27, 'peSpread': 0.062195}, {'date': '2026-12-02', 'close': 4050.0, 'peSpread': 0.0625}]
        out = collect.ebs_frame(rows)
        self.assertEqual(list(out.columns), ['日期', '沪深300指数', '股债利差', '股债利差均线'])
        self.assertEqual(str(out['日期'].iloc[-1]), '2026-12-02')
        self.assertAlmostEqual(out['股债利差'].iloc[-1], 0.0625)
        self.assertTrue(out['股债利差均线'].isna().all())

    def test_average_column_is_kept_when_present(self):
        rows = [{'date': '2026-12-01', 'close': 4082.27, 'peSpread': 0.062195, 'peSpreadAverage': 0.0617}]
        self.assertAlmostEqual(collect.ebs_frame(rows)['股债利差均线'].iloc[0], 0.0617)


if __name__ == '__main__':
    unittest.main()
