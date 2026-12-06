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


class PagesCheckTest(unittest.TestCase):
    """报头的站内页签：四个入口都在，且正好标出一个当前页。"""
    TABS = ('<nav class="pages" aria-label="站内页面"><a href="./" aria-current="page">每日复盘</a><a href="lab.html">研究看板</a>'
            '<a href="vault.html">实操页</a><a href="desk.html">研究台账</a></nav>')

    def pages(self, html):
        out = []
        check_site.check_pages(html, '首页', out)
        return out

    def test_full_tabs_pass(self):
        self.assertEqual(self.pages('<header>' + self.TABS + '</header>'), [])

    def test_templates_carry_tabs(self):
        scripts = Path(__file__).resolve().parent.parent / 'scripts'
        for name in ('template.html', 'lab.html', 'desk.html'):
            self.assertEqual(self.pages((scripts / name).read_text(encoding='utf-8')), [], name)

    def test_missing_or_ambiguous(self):
        self.assertTrue(self.pages('<nav class="toc" id="toc"><a href="lab.html">研究</a></nav>'))
        self.assertTrue(self.pages(self.TABS.replace('<a href="lab.html">研究看板</a>', '')))
        self.assertTrue(self.pages(self.TABS.replace(' aria-current="page"', '')))


class DeskCheckTest(unittest.TestCase):
    """研究台账：站内只放解密壳，首页导航有入口；壳里混进台账内容或丢了解密入口都要拦下。"""
    NAV = '<nav class="toc" id="toc"><a href="lab.html">研究</a><a class="lock2" href="desk.html">研究台账 · 需密码</a></nav>'
    SHELL = (Path(__file__).resolve().parent.parent / 'scripts' / 'desk.html').read_text(encoding='utf-8')

    def desk(self, index, html):
        out = []
        check_site.check_desk(index, out, html)
        return out

    def test_shell_passes(self):
        self.assertEqual(self.desk(self.NAV, self.SHELL), [])

    def test_missing_nav_link(self):
        self.assertTrue(self.desk('<nav class="toc" id="toc"><a href="lab.html">研究</a></nav>', self.SHELL))

    def test_content_in_shell_or_no_decrypt(self):
        leaked = self.SHELL.replace('</body>', '<script type="application/json" id="wb-data">{}</script></body>')
        self.assertTrue(self.desk(self.NAV, leaked))
        self.assertTrue(self.desk(self.NAV, self.SHELL.replace("fetch('desk.json", "fetch('other.json")))


if __name__ == '__main__':
    unittest.main()


class InsightBudgetCheckTest(unittest.TestCase):
    """“股票放多少”这一块：模拟账户实际用的比例（聚合数）放行，多余字段拦下。"""
    PAGE = ''.join(f'<div id="{i}"></div>' for i in ('m_budget', 'm_attr', 'm_fwd', 'c_budget', 'c_attr_blocks', 'c_attr_styles', 'c_fwd'))
    BUDGET = dict(period=['2010', '2026'], paths=20, limit=-30.0, chosen=55, in_use=65, since='2026-12-07', note='',
                  parts=[dict(name='价量十只', share=37.14), dict(name='T5 稳进', share=27.86), dict(name='国债', share=35.0)],
                  rows=[dict(share=65, ann=10.96, mdd=-24.92, mdd_worst=-29.35)])

    def run_check(self, budget):
        out = []
        check_site.check_insight(dict(models=dict(insight=dict(updated='2026-12-06', budget=budget))), self.PAGE, out)
        return out

    def test_in_use_fields_pass(self):
        self.assertEqual(self.run_check(self.BUDGET), [])

    def test_extra_fields_are_blocked(self):
        self.assertTrue(self.run_check(dict(self.BUDGET, holdings=['x'])))
        self.assertTrue(self.run_check(dict(self.BUDGET, parts=[dict(name='价量十只', share=37.14, code='x')])))
