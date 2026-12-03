"""部署自检里“挖掘公式复查”这一段：聚合数字放行，公式文本、内部列名和多余字段拦下。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import check_site

HTML = '<p class="sub" id="m_fml" hidden></p>'
CLEAN = dict(updated='2026-12-03', total=76, counts={'可做多头': 9, '只适合排除': 36, '信息弱': 14, '分组退化': 9, '样本不足': 8}, covered=21,
             long_new=7, themes=[dict(name='价格与成交量不同步', n=3), dict(name='成交量水平低', n=2)], best=[5.7, 8.6], matched=[147, 160])


def problems(block, html=HTML):
    out = []
    check_site.check_formula_recalc(dict(models=dict(formula_recalc=block)), html, out)
    return out


class FormulaRecalcCheckTest(unittest.TestCase):
    def test_aggregate_block_passes(self):
        self.assertEqual(problems(CLEAN), [])
        self.assertEqual(problems(None), [])                     # 没有这一段时不检查

    def test_formula_text_and_internal_names_are_blocked(self):
        for name in ('Corr($vwap,$volume,20d)', 'turn20 低', 'seed13 的公式'):
            with self.subTest(name=name):
                self.assertTrue(problems(dict(CLEAN, themes=[dict(name=name, n=1)])))

    def test_extra_fields_and_missing_block_on_page_are_blocked(self):
        self.assertTrue(problems(dict(CLEAN, formulas=['x'])))
        self.assertTrue(problems(dict(CLEAN, themes=[dict(name='成交量水平低', n=2, formula='x')])))
        self.assertTrue(problems(CLEAN, html='<p></p>'))

    def test_recheck_allows_only_counts_and_ranges(self):
        ok = dict(of=7, kept=4, clear=0, delta=[2.1, 11.0], pv_corr=[.64, .69], candidates=0)
        self.assertEqual(problems(dict(CLEAN, recheck=ok)), [])
        self.assertTrue(problems(dict(CLEAN, recheck=dict(ok, formulas=['x']))))

    def test_recheck_rows_allow_ic_but_not_formula_text(self):
        row = dict(name='成交量起伏小', ic=-.046, ic_t=-9.6, ic_res=-.021, ic_res_t=-6.7, verdict='可做多头', delta=11.0)
        ok = dict(of=7, kept=4, clear=0, delta=[2.1, 11.0], pv_corr=[.64, .69], candidates=0, rows=[row])
        self.assertEqual(problems(dict(CLEAN, recheck=ok)), [])
        self.assertTrue(problems(dict(CLEAN, recheck=dict(ok, rows=[dict(row, formula='Std($volume,40d)')]))))
        self.assertTrue(problems(dict(CLEAN, recheck=dict(ok, rows=[dict(row, name='Std($volume,40d)')]))))
        self.assertTrue(problems(dict(CLEAN, recheck=dict(ok, rows=[dict(row, name='turn20 起伏')]))))


if __name__ == '__main__':
    unittest.main()
