"""Actions 运行摘要：哪一步没取到、哪些数据落后，要在摘要和告警里都看得到。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import report


class ReportTest(unittest.TestCase):
    LOG = {'date': '2026-12-04', 'at': '2026-12-05 05:42', 'wave': 'close', 'ok': 1, 'total': 2,
           'steps': [{'step': '指数日线', 'ok': True}, {'step': '乐咕估值与宽度', 'ok': False, 'err': "ebs: KeyError('peSpreadAverage')\n第二行"}]}
    DATA = {'asof': '2026-12-04', 'x': {'errors': [{'block': '行业'}]},
            'freshness': [{'name': '股债利差', 'date': '2026-12-01', 'lag': 3}, {'name': '融资余额', 'date': '2026-12-03', 'lag': 1}]}

    def test_summary_lists_failed_step_and_stale_source(self):
        md, warns = report.render(self.LOG, self.DATA)
        self.assertIn('2 步里 1 步取到', md)
        self.assertIn('| 乐咕估值与宽度 | 没取到 |', md)
        self.assertIn('| 股债利差 | 2026-12-01 | 3 |', md)
        self.assertNotIn('融资余额', md)                              # 晚一天属正常，不列
        self.assertEqual(len(warns), 3)                              # 一步采集失败、一项数据落后、一个判断块没算出来
        self.assertTrue(all('\n' not in w for w in warns))

    def test_clean_run_has_no_warnings(self):
        log = {**self.LOG, 'ok': 2, 'steps': [{'step': '指数日线', 'ok': True}, {'step': '两融账户', 'ok': True}]}
        md, warns = report.render(log, {'asof': '2026-12-04', 'x': {}, 'freshness': [{'name': '融资余额', 'date': '2026-12-03', 'lag': 1}]})
        self.assertEqual(warns, [])
        self.assertIn('各项数据都跟上了', md)

    def test_missing_files_do_not_crash(self):
        md, warns = report.render(None, None)
        self.assertIn('采集', md)
        self.assertEqual(warns, [])


if __name__ == '__main__':
    unittest.main()
