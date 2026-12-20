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

    def test_size_stress_requires_three_consistent_aggregate_series(self):
        page = self.PAGE + '<div id="m_size_stress"><div id="c_size_stress"></div><table id="m_size_stress_tb"></table></div>'
        rows = [dict(name=n, ann=10, mdd=-24, mdd_worst=-29, cap25=55, cap30=65, worstSeries=[-18,-20,-22,-24,-26,-29,-32,-33,-37,-42,-44,-47,-51])
                for n in ('原规则', '提高市值门槛', '等量随机剔除')]
        data = dict(share=65, shares=list(range(40, 101, 5)), paths=20, period=['2010-01-08', '2026-11-27'],
                    gain=0, loss=0, improved=14, rows=rows, note='历史回放')

        def check(html=page):
            errors = []
            check_site.check_insight(dict(models=dict(insight=dict(sizeStress=data))), html, errors)
            return errors

        self.assertEqual(check(), [])
        self.assertTrue(check(self.PAGE))
        rows[0]['holding'] = '不可公开'
        self.assertTrue(check())
        rows[0].pop('holding')
        rows[1]['worstSeries'][5] = -27
        self.assertTrue(check())
        rows.pop()
        self.assertTrue(check())

    def test_extra_fields_are_blocked(self):
        self.assertTrue(self.run_check(dict(self.BUDGET, holdings=['x'])))
        self.assertTrue(self.run_check(dict(self.BUDGET, parts=[dict(name='价量十只', share=37.14, code='x')])))


class SpeciesStatusCheckTest(unittest.TestCase):
    """实验物种状态：回收池是正式状态应放行，未知状态仍拦下。"""
    MODEL_NAMES = ('NN3T1', 'NN3W20', 'PVPLUS', 'PVW', 'PVO', 'PVPLUSB', 'PVWB', 'PVT', 'PVTB', 'PVENS',
                   'B_PV2', 'ARCH3', 'MT1', 'EV11', 'EV12', 'SEQ1', 'LIST1', 'LIST2', 'TDW1', 'TDW2',
                   'TDW3', 'HUBER', 'HUBERM', 'FMA1', 'FMB1', 'v1', 'P14', 'LGB', 'T5', 'NN3', 'NN3S',
                   'C1', 'ABLCORE', 'ABLPV', 'ABLMOD', 'ABLFUND', 'ABLF2', 'ONLYPV', 'ONLYFUND', 'ONLYMOD',
                   'R3_IRANK_G', 'R3_IRANK_25', 'R3_IRANK_50', 'R3_IRANK_100', 'R3_IRANK_50P')

    def lab(self, status):
        year = [None] * 7 + [{'return_pct': 0.0, 'band_pct': None}]
        record = dict(id='X1', conclusion='完成', metrics='')
        return dict(
            schema=2,
            strategies=[dict(name='策略A', group='回测', rule='规则', period=['2020-01-01'], paths=1,
                             annual_pct=0.0, sharpe=0.0, calmar=0.0, drawdown_pct=0.0, worst_year_pct=0.0)],
            accounts=[dict(name='账户A', start='2020-01-01', end='2020-01-01', latest_nav=1.0, return_pct=0.0,
                           series=[['2020-01-01', 1.0]],
                           benchmarks=[dict(name=n, return_pct=0.0, series=[['2020-01-01', 1.0]])
                                       for n in ('沪深300', '中证1000', '中证2000')])],
            models=[dict(name=n, delta_pp=0.0, nw_t=0.0, wins=None, conclusion='结论', category='类别',
                         structure='结构', features='特征', target='目标', seeds=None, date='2020-01-01', note='')
                    for n in self.MODEL_NAMES],
            annual=[dict(name=n, group=g, end='2026-01-01', values=year)
                    for g, n in (('回测', 'NN3T1 候选池 100 只'), ('回测', '策略A'), ('模拟账户', '账户A'))],
            factors=dict(rounds=0, families=[], models=[], events=[]),
            experiments=dict(
                total=1, bans=[], gates=[],
                species=[dict(name='基本面月频', status=status, representative=record, records=[record])]),
            dataset=dict(samples=0, period='', unavailable_days=0, fields=[], review_count=0,
                         agreement_fields=[], agreement=[], event_windows=[], events=[], predictions=[]),
        )

    def test_recycle_status_passes(self):
        check_site.validate_lab(self.lab('回收'))

    def test_unknown_status_is_blocked(self):
        with self.assertRaisesRegex(ValueError, '物种状态无效'):
            check_site.validate_lab(self.lab('放弃'))


class ExecutionReviewTest(unittest.TestCase):
    def setUp(self):
        import json
        path = Path(__file__).resolve().parents[1] / 'data' / 'execution_review.json'
        self.data = json.loads(path.read_text(encoding='utf-8'))

    def test_aggregate_only(self):
        self.assertTrue(check_site.valid_execution(self.data))
        for key in ['code', 'portfolio', 'path', 'label']:
            self.data['rows'][0]['full'][key] = 'forbidden'
            self.assertFalse(check_site.valid_execution(self.data))
            del self.data['rows'][0]['full'][key]

    def test_scope_and_counts(self):
        first = self.data['rows'][0]
        for key, value in [('method', 'other'), ('budget', 50), ('both', 4), ('both', False)]:
            self.assertFalse(check_site.valid_execution(dict(self.data, rows=[dict(first, **{key: value})]
                                                               + self.data['rows'][1:])))
        self.assertFalse(check_site.valid_execution(dict(self.data, end='2020-01-02')))
        self.assertFalse(check_site.valid_execution(dict(self.data, rows=self.data['rows'][:-1])))
        self.assertFalse(check_site.valid_execution(dict(self.data, rows=self.data['rows'][:2]*4)))

    def test_numbers_are_finite_and_plausible(self):
        for key, value in [('annual', float('inf')), ('sharpe', '1.2'), ('loss', -1), ('calmar', False),
                           ('exposure', 120), ('passCount', 7), ('passCount', 2.5)]:
            row = self.data['rows'][0]['recent']
            old = row[key]
            row[key] = value
            self.assertFalse(check_site.valid_execution(self.data))
            row[key] = old


class CashReviewTest(unittest.TestCase):
    def setUp(self):
        import json
        file = Path(__file__).resolve().parents[1] / 'data' / 'cash_review.json'
        self.data = json.loads(file.read_text(encoding='utf-8'))

    def test_frozen_summary_and_no_private_fields(self):
        self.assertTrue(check_site.valid_cash_review(self.data))
        self.assertFalse(check_site.valid_cash_review(dict(self.data, portfolio=[])))
        self.data['starts'][0]['code'] = 'hidden'
        self.assertFalse(check_site.valid_cash_review(self.data))

    def test_verified_paths_and_windows(self):
        # 逐点核过的定版快照。保护年化、回撤和达标数捕捉不到的中间值。
        import hashlib
        import json
        payload = json.dumps(self.data, sort_keys=True, separators=(',', ':')).encode()
        self.assertEqual(hashlib.sha256(payload).hexdigest(),
                         '18d4415acc2dcdf42c4ec52f64f80865bf4c66db1d3d98ad6f8603abd2f955f5')

    def test_no_gaps_or_substituted_dates(self):
        for key in ('standard', 'stress', 'benchmark'):
            for bad in (None, 'x', True, float('inf'), -1):
                self.assertFalse(check_site.valid_cash_review(
                    dict(self.data, **{key: [bad] + self.data[key][1:]})))
        self.data['benchmark'][self.data['dates'].index('2022-09-02')] = 1.0
        self.assertFalse(check_site.valid_cash_review(self.data))

    def test_independent_checks(self):
        for key in ('dates', 'standard', 'stress', 'benchmark', 'starts'):
            self.assertFalse(check_site.valid_cash_review(dict(self.data, **{key: self.data[key][:-1]})))
        self.assertFalse(check_site.valid_cash_review(dict(self.data, stress=self.data['standard'])))
        self.data['starts'][0]['full20'] = [True, -10]
        self.assertFalse(check_site.valid_cash_review(self.data))


if __name__ == '__main__':
    unittest.main()
