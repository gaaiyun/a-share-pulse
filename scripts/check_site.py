"""部署前自检：数据能解析、关键块在、页面脚本语法没问题。不通过就不提交不部署，线上继续显示上一版。

    python scripts/check_site.py
"""
import csv
import json
import re
import subprocess
import sys
import unicodedata
from datetime import date
from html import unescape
from math import isfinite, prod
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / 'site'



LAB_FORBIDDEN = {
    '证券代码': r'(?<!\d)\d{6}(?!\d)',
    '本机路径或用户名': (
        r'(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\[\w.-]+\\|(?:[/\\](?:Users|home)[/\\])'
        r'|(?:^|[\s/\\])~[/\\]|\b(?:gaaiy(?:un)?|(?:user(?:name)?|用户名)\s*[:=]\s*\w+)\b'
    ),
    '设备或算力': (
        r'\b(?:GPU|CUDA|VRAM|TPU|ROCm|RTX|GTX|GeForce|Tesla|Radeon|Intel|NVIDIA|AMD)\b'
        r'|(?<![\d.])\b(?:[345]\d[56789]\d\s*(?:Ti|SUPER)?|[AHBL]\s*(?:20|40|80|100|200)|MI\d{3})\b'
        r'|显卡|算力|显存'
    ),
    '模型或接口供应商': (
        r'\b(?:OpenAI|ChatGPT|GPT(?:[- ._]\d+)?|Claude|Anthropic|DeepSeek|V4[.\d-]*(?:Flash|Pro)'
        r'|Qwen|Gemini|Google|Grok|Kimi|Moonshot(?:AI)?|GLM|Zhipu|SiliconFlow|OpenRouter'
        r'|ByteDance|Seed-OSS|Doubao|Llama|Meta AI|Mistral|NVIDIA|Azure|Cohere|Baidu|ERNIE|Hunyuan|Tencent'
        r'|Alibaba|DashScope|Eastmoney|AkShare|Tushare|Wind|Choice|JQData)\b'
        r'|东方财富|东财|硅基流动|通义千问|智谱|火山引擎|豆包|文心一言|混元|月之暗面|聚宽'
    ),
    '凭据或用量': (
        r'\b(?:tokens?|api[_ -]?key|access[_ -]?key|password|secret|authorization|bearer|'
        r'sk-[a-z0-9_-]{8,}|(?:AKIA|ASIA)[A-Z0-9]{16}|gh[pousr]_[a-z0-9]{16,}|'
        r'github_pat_[a-z0-9_]{16,}|AIza[a-z0-9_-]{15,})\b'
        r'|-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|密钥|口令'
    ),
    '持仓明细字段': (
        r'\b(?:tranches|holdings|positions|stock_codes|stock_names|ticker|symbol|security_code)\b'
        r'|持仓名单|持仓明细|持仓列表'
    ),
    '完整因子表达式': (
        r'(?<!\w)(?:CsRank|CsDemean|CsZScore|TsRank|TsMin|TsMax|IfElse|Mul|Div|Sub|Add|'
        r'Delta|Delay|Corr|Cov|TsMean|Mean|Rank|ZScore|Shift|Where|Rolling)\s*\('
        r'|\$[a-z_]\w*|\b(?:main_flow\w*|ins_net60|sue_kf)\b'
    ),
    '外部地址': r'\b(?:https?|ftp|ssh|file)://',
}
LAB_TOP = 'schema strategies accounts models annual factors experiments dataset'
LAB_MODEL = 'name delta_pp nw_t wins excess_pct conclusion'
LAB_MODEL_DETAIL = 'name delta_pp nw_t wins conclusion category structure features target seeds date note'
LAB_FM = 'name evaluated historical_admitted admitted invalid fitness_median incremental_ic_median validation_2024_median'
LAB_RECORD = 'id conclusion metrics'
LAB_YEARS = range(2019, 2027)


def lab_keys(row, keys):
    if type(row) is not dict or set(row) != set(keys.split()):
        raise ValueError('字段结构')


def lab_num(value):
    if value is not None and (type(value) not in (int, float) or not isfinite(value)):
        raise ValueError('应为有限数值或空')


def lab_points(points):
    previous = ''
    for day, value in points:
        date.fromisoformat(day)
        lab_num(value)
        if day <= previous or value is None or value <= 0:
            raise ValueError('净值序列无序或含无效值')
        previous = day


def validate_lab(d):
    lab_keys(d, LAB_TOP)
    if d['schema'] != 2 or not all(d[key] for key in LAB_TOP.split()[1:]):
        raise ValueError('版本或分区缺失')
    for row in d['strategies']:
        lab_keys(row, 'name group rule period paths annual_pct sharpe calmar drawdown_pct worst_year_pct')
        for k in ('paths', 'annual_pct', 'sharpe', 'calmar', 'drawdown_pct', 'worst_year_pct'):
            lab_num(row[k])
        for day in row['period']:
            date.fromisoformat(day)
    for row in d['accounts']:
        lab_keys(row, 'name start end latest_nav return_pct series benchmarks')
        lab_points(row['series'])
        date.fromisoformat(row['start'])
        date.fromisoformat(row['end'])
        lab_num(row['latest_nav'])
        lab_num(row['return_pct'])
        if not row['series'] or row['start'] > row['series'][0][0] or row['series'][-1] != [row['end'], row['latest_nav']]:
            raise ValueError('模拟账户日期或最新净值不一致')
        if [b['name'] for b in row['benchmarks']] != ['沪深300', '中证1000', '中证2000']:
            raise ValueError('基准指数缺失')
        for b in row['benchmarks']:
            lab_keys(b, 'name return_pct series')
            lab_points(b['series'])
            lab_num(b['return_pct'])
            if b['series'] and (b['series'][0] != [row['start'], 1] or b['series'][-1][0] > row['end']):
                raise ValueError('指数与账户期间不一致')
    model_names = set()
    for row in d['models']:
        lab_keys(row, LAB_MODEL_DETAIL)
        for k in ('delta_pp', 'nw_t'):
            lab_num(row[k])
        for k in ('name', 'category', 'structure', 'features', 'target', 'conclusion'):
            if not isinstance(row[k], str) or not row[k]:
                raise ValueError('模型说明缺失')
        date.fromisoformat(row['date'])
        if row['seeds'] is not None and (type(row['seeds']) is not int or row['seeds'] < 0):
            raise ValueError('种子数无效')
        if row['wins'] is not None and not re.fullmatch(r'\d+/\d+', row['wins']):
            raise ValueError('胜年无效')
        if row['name'] in model_names:
            raise ValueError('模型重复')
        model_names.add(row['name'])
    required_models = {'NN3T1', 'NN3W20', 'PVPLUS', 'PVW', 'PVO', 'PVPLUSB', 'PVWB', 'PVT', 'PVTB',
                       'PVENS', 'B_PV2', 'ARCH3', 'MT1', 'EV11', 'EV12', 'SEQ1', 'LIST1', 'LIST2',
                       'TDW1', 'TDW2', 'TDW3', 'HUBER', 'HUBERM', 'FMA1', 'FMB1',
                       'v1', 'P14', 'LGB', 'T5', 'NN3', 'NN3S', 'C1',
                       'ABLCORE', 'ABLPV', 'ABLMOD', 'ABLFUND', 'ABLF2', 'ONLYPV', 'ONLYFUND', 'ONLYMOD',
                       *('R3_IRANK_' + suffix for suffix in ('G', '25', '50', '100', '50P'))}
    if not required_models.issubset(model_names):
        raise ValueError('模型一览缺失')

    annual_names = set()
    for row in d['annual']:
        lab_keys(row, 'name group end values')
        end = date.fromisoformat(row['end'])
        if len(row['values']) != len(LAB_YEARS) or row['group'] not in {'回测', '10 万配置', '模拟账户', '指数参照'}:
            raise ValueError('逐年收益区间无效')
        key = (row['group'], row['name'])
        if key in annual_names:
            raise ValueError('逐年收益策略重复')
        annual_names.add(key)
        observed = [year for year, value in zip(LAB_YEARS, row['values']) if value is not None]
        if not observed or observed[-1] != end.year:
            raise ValueError('逐年收益末日不一致')
        for value in (x for x in row['values'] if x is not None):
            lab_keys(value, 'return_pct band_pct')
            mid = value['return_pct']
            lab_num(mid)
            if mid is None or mid <= -100:
                raise ValueError('逐年收益无效')
            if value['band_pct'] is not None:
                low, high = value['band_pct']
                lab_num(low)
                lab_num(high)
                if not -100 < low <= mid <= high:
                    raise ValueError('收益分位区间无效')
    required_annual = {('回测', 'NN3T1 候选池 100 只'),
                       *(('10 万配置' if row['group'] == '10 万配置' else '回测', row['name']) for row in d['strategies']),
                       *(('模拟账户', row['name']) for row in d['accounts'])}
    if not required_annual.issubset(annual_names):
        raise ValueError('逐年收益缺少策略或账户')
    f = d['factors']
    lab_keys(f, 'rounds families models events')
    lab_num(f['rounds'])
    for row in f['families']:
        lab_keys(row, LAB_FM + ' construction void')
        if type(row['void']) is not bool or (row['void'] and (row['admitted'] or row['invalid'] != row['evaluated'])):
            raise ValueError('作废因子统计不一致')
    for row in f['models']:
        lab_keys(row, LAB_FM)
        if not re.fullmatch(r'模型 \d{2}|未记模型', row['name']):
            raise ValueError('模型未匿名')
    for row in f['families'] + f['models']:
        for k in LAB_FM.split()[1:]:
            lab_num(row[k])
        if not 0 <= row['admitted'] <= row['historical_admitted'] <= row['evaluated']:
            raise ValueError('入库数不一致')
    for row in f['events']:
        lab_keys(row, LAB_MODEL + ' construction coverage_pct residual_ic')
        for k in ('delta_pp', 'nw_t', 'excess_pct', 'coverage_pct', 'residual_ic'):
            lab_num(row[k])
    e = d['experiments']
    lab_keys(e, 'total species bans gates')
    for s in e['species']:
        lab_keys(s, 'name status representative records')
        if s['status'] not in {'活跃', '休眠', '禁区', '回收'}:
            raise ValueError('物种状态无效')
        if s['representative'] not in s['records']:
            raise ValueError('代表实验未登记')
        for row in s['records']:
            lab_keys(row, LAB_RECORD)
    if e['total'] != sum(len(s['records']) for s in e['species']):
        raise ValueError('登记总数不一致')
    for rows, width in ((e['bans'], 3), (e['gates'], 4)):
        if not all(len(row) == width and all(isinstance(x, str) for x in row) for row in rows):
            raise ValueError('门检或禁区记录不完整')
    t = d['dataset']
    lab_keys(t, 'samples period unavailable_days fields review_count agreement_fields agreement event_windows events predictions')
    for row in t['agreement']:
        lab_keys(row, 'pair rates kappa')
        for values in (row['rates'], row['kappa']):
            if values is not None:
                if len(values) != len(t['agreement_fields']):
                    raise ValueError('一致性表字段不完整')
                for value in values:
                    lab_num(value)
    for row in t['events']:
        lab_keys(row, 'name n windows')
        if len(row['windows']) != len(t['event_windows']):
            raise ValueError('事件窗口不完整')
        for change, stat, n in row['windows']:
            for value in (change, stat, n):
                lab_num(value)
    for row in t['predictions']:
        lab_keys(row, 'target name n positive weekly_auc weekly_delta pooled_auc pooled_delta hit_pct hit_delta_pp')
        for k in set(row) - {'name', 'target'}:
            lab_num(row[k])


def lab_strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from lab_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from lab_strings(item)
    elif isinstance(value, str):
        yield value


def normalize(text):
    return unicodedata.normalize('NFKC', unescape(text)).replace('\u200b', '').replace('\ufeff', '')


def stock_name_pattern():
    names = set()
    for path in (ROOT / 'data/raw/spot_latest.csv', ROOT / 'data/lhb_daily.csv'):
        if path.is_file():
            with path.open(encoding='utf-8-sig', newline='') as stream:
                for row in csv.DictReader(stream):
                    name = re.sub(r'\s+', '', normalize(row.get('name', '')))
                    if name:
                        names.add(name)
    if not names:
        raise ValueError('缺少证券名称参照数据')
    return re.compile('|'.join(map(re.escape, sorted(names, key=lambda x: (-len(x), x)))), re.I)


def check_lab(html, payload, home=''):
    problems = []
    pages = (('lab.html', html), ('首页研究板块', home))
    sources = (*pages, ('lab.json', '\n'.join(lab_strings(payload))))
    for name, source in sources:
        for label, pattern in LAB_FORBIDDEN.items():
            if re.search(pattern, normalize(source), re.I):
                problems.append(f'{name} 含禁用内容（{label}）')
    construction = [r['construction'] for key in ('families', 'events') for r in payload['factors'][key]]
    if any(re.search(r'\b[A-Za-z]\w*\s*[+*/^=-]\s*[A-Za-z0-9_]\w*\b', s) for s in construction):
        problems.append('lab.json 含禁用内容（完整因子表达式）')
    names = stock_name_pattern()
    # 再扫描去标签后的可见文本，以识别被内部标签分开的简称。
    for name, source in sources:
        visible = re.sub(r'<(script|style)\b[^>]*>.*?</\1>', '', source, flags=re.I | re.S)
        visible = re.sub(r'</?(?:span|b|i|em|strong)\b[^>]*>', '', visible, flags=re.I)
        visible = re.sub(r'<[^>]+>', '\n', visible)
        source += '\n' + visible
        if any(names.search(re.sub(r'[ \t\u3000]+', '', line)) for line in normalize(source).splitlines()):
            problems.append(f'{name} 含禁用内容（证券名称）')
    return problems


BEST_INTERNAL = r'C1|R1|PVPLUS|PVW|NN3T1|FAC1|EVT_|MIX\w|AWF|DL10|B4060|EQ4|袖|影子'


FACTOR_INTERNAL = r'[a-z]{2,}_[a-z0-9]+|\b(?:ret|vol|turn|amt|mf|zt|dt|max|skew)\d+\b|NN3|R1\b'


def check_factor_audit(model, html, problems):
    """选股模型「手工因子体检」：只放聚合数字和白话名称，不含内部列名、证券代码或名称。"""
    audit = ((model or {}).get('models') or {}).get('factor_audit')
    if not audit:
        return
    if 'id="m_fac"' not in html:
        problems.append('首页缺少因子体检')
    text = normalize('\n'.join(lab_strings(audit)))
    for label, pattern in LAB_FORBIDDEN.items():
        if re.search(pattern, text, re.I):
            problems.append(f'因子体检含禁用内容（{label}）')
    shown = '\n'.join(str(r.get(k, '')) for r in audit.get('rows') or [] for k in ('name', 'family', 'verdict'))
    if re.search(FACTOR_INTERNAL, shown):
        problems.append('因子体检含内部列名')
    names = stock_name_pattern()
    if any(names.search(re.sub(r'[ \t　]+', '', line)) for line in text.splitlines()):
        problems.append('因子体检含禁用内容（证券名称）')
    allowed = {'name', 'family', 'ic', 'ic_t', 'top', 'top_t', 'bottom', 'bottom_t', 'q', 'verdict', 'unique'}
    if any(set(r) - allowed for r in audit.get('rows') or []):
        problems.append('因子体检含多余字段')
    if set(audit) - {'updated', 'periods', 'counts', 'unique', 'total', 'rows'}:
        problems.append('因子体检含多余字段')


def check_formula_recalc(model, html, problems):
    """选股模型「挖掘公式复查」：只放条数、白话类名和区间，不含公式文本或内部列名。"""
    block = ((model or {}).get('models') or {}).get('formula_recalc')
    if not block:
        return
    if 'id="m_fml"' not in html:
        problems.append('首页缺少挖掘公式复查')
    if set(block) - {'updated', 'total', 'counts', 'covered', 'long_new', 'themes', 'best', 'matched', 'recheck'}:
        problems.append('挖掘公式复查含多余字段')
    recheck = block.get('recheck') or {}
    if set(recheck) - {'of', 'kept', 'clear', 'delta', 'pv_corr', 'candidates', 'rows'}:
        problems.append('挖掘公式复查含多余字段')
    if any(set(r) - {'name', 'ic', 'ic_t', 'ic_res', 'ic_res_t', 'verdict', 'delta'} for r in recheck.get('rows') or []):
        problems.append('挖掘公式复查含多余字段')
    if re.search(r'[$()]|seed\d|' + FACTOR_INTERNAL, '\n'.join(str(r.get('name', '')) for r in recheck.get('rows') or [])):
        problems.append('挖掘公式复查含公式文本或内部列名')
    if any(set(t) - {'name', 'n'} for t in block.get('themes') or []):
        problems.append('挖掘公式复查含多余字段')
    text = normalize('\n'.join(lab_strings(block)))
    for label, pattern in LAB_FORBIDDEN.items():
        if re.search(pattern, text, re.I):
            problems.append(f'挖掘公式复查含禁用内容（{label}）')
    if re.search(r'[$()]|seed\d|' + FACTOR_INTERNAL, '\n'.join(t.get('name', '') for t in block.get('themes') or [])):
        problems.append('挖掘公式复查含公式文本或内部列名')


def check_best(model, html, problems):
    """选股模型「当前最好的组合、模型与因子」：只放聚合数字，不含内部实验编号、证券代码或名称。"""
    best = ((model or {}).get('models') or {}).get('best')
    if not best:
        return
    if 'id="m_best"' not in html:
        problems.append('首页缺少最好组合榜单')
    text = normalize('\n'.join(lab_strings(best)))
    for label, pattern in LAB_FORBIDDEN.items():
        if re.search(pattern, text, re.I):
            problems.append(f'最好组合榜单含禁用内容（{label}）')
    if re.search(BEST_INTERNAL, text):
        problems.append('最好组合榜单含内部实验编号')
    for review in best.get('reviews', []):
        if not isinstance(review, dict) or set(review) != {'title', 'text'} or not all(isinstance(v, str) for v in review.values()):
            problems.append('同期复核只允许公开标题和摘要')
    if 'extended' in best:
        try:
            models = model['models']
            curve = models['curve']
            if models['order'][:2] != ['tilt', 'neutral'] or curve['d'][-1] != models['end']:
                raise ValueError('配对顺序或结束日期')
            for k in ('tilt', 'neutral'):
                lab_points(zip(curve['d'], curve[k], strict=True))
                if set(models['years'][k]) != set(models['years']['nn3']):
                    raise ValueError('分年区间')
                if abs(curve[k][-1] / curve['ew'][-1] - prod(1 + v for v in models['years'][k].values())) > .0001:
                    raise ValueError('分年超额与曲线不符')
            x = best['mechanism']
            lab_keys(x, 'net buy keep three ten fifty width sector style within other cost stock baseTurn tiltTurn top3 top10 top50 strict3 trim count strictCount')
            if (any(type(x[k]) is not int or x[k] <= 0 for k in ('count', 'strictCount'))
                    or x['strictCount'] > x['count'] or 'id="m_mechanism"' not in html):
                raise ValueError('集中归因缺失')
            for k, row in x.items():
                if k in ('count', 'strictCount'):
                    continue
                if len(row) != 6 or None in row or row[2] > row[3] or row[4] > row[5]:
                    raise ValueError('归因区间异常')
                for v in row:
                    lab_num(v)
            for i in range(2):
                if (abs(x['net'][i] - x['buy'][i] - x['keep'][i]) > .00001
                        or abs(x['width'][i] - x['three'][i] + x['fifty'][i]) > .00001
                        or abs(x['stock'][i] - sum(x[k][i] for k in ('sector', 'style', 'within', 'other', 'cost'))) > .00001):
                    raise ValueError('归因合计不符')
            lab_keys(best['crash'], 'base mg')
            for item in best['stress']:
                lab_keys(item, 'period tilt base draw control interval')
                for v in [item['tilt'], item['base'], item['draw'], item['control'], *item['interval']]:
                    lab_num(v)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            problems.append(f'融资延长回测异常（{exc}）')
    for field_name in ('margin', 'extended'):
        if field_name not in best:
            continue
        try:
            m = best[field_name]
            lab_keys(m, 'start dates rows gaps interval')
            date.fromisoformat(m['start'])
            for field in ('gaps', 'interval'):
                if len(m[field]) != 2:
                    raise ValueError('对照数量')
                for v in m[field]:
                    lab_num(v)
            expected = {(k, n) for k in (30, 300) for n in ('融资倾斜', '纯价量')}
            for row in m['rows']:
                lab_keys(row, 'name keep end ann mdd recent values')
                expected.remove((row['keep'], row['name']))
                lab_points(zip(m['dates'], row['values'], strict=True))
                for key in ('end', 'ann', 'mdd', 'recent'):
                    lab_num(row[key])
                if abs(row['end'] - row['values'][-1]) > 0.0051:
                    raise ValueError('期末总值')
            if expected or 'id="m_margin"' not in html:
                raise ValueError('缺少对照或图表')
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            problems.append(f'融资倾斜对照异常（{exc}）')
    names = stock_name_pattern()
    if any(names.search(re.sub(r'[ \t　]+', '', line)) for line in text.splitlines()):
        problems.append('最好组合榜单含禁用内容（证券名称）')
    for g in best.get('groups') or []:
        for r in g.get('rows') or []:
            if set(r) - {'name', 'desc', 'role', 'ref', 'ann', 'sharpe', 'mdd', 'worst', 'corr_pv', 'vs'}:
                problems.append('最好组合榜单含多余字段')
                return


INSIGHT_FIELDS = {
    '': {'updated', 'attribution', 'budget', 'forward', 'sizeStress'},
    'sizeStress': {'share', 'shares', 'paths', 'period', 'gain', 'loss', 'improved', 'rows', 'note'},
    'sizeStress.rows': {'name', 'ann', 'mdd', 'mdd_worst', 'cap30', 'cap25', 'worstSeries'},
    'attribution': {'period', 'weeks', 'paths', 'objects', 'blocks', 'styles', 'years', 'yearly', 'note'},
    # exposure：九项风格的平均暴露（和 styles 同序）；yearly：这个对象自己的分年拆分（和顶层 yearly 同形）。都是聚合数，可有可无
    'attribution.objects': {'name', 'total', 'blocks', 'bands', 'style', 'specific_t', 'exposure', 'yearly'},
    # chosen：留 5 个点余量时按规则反推的上限；in_use / since / parts：模拟账户实际用的股票类比例、起用日和三部分各占多少
    'budget': {'period', 'paths', 'limit', 'chosen', 'in_use', 'since', 'parts', 'rows', 'note'},
    'budget.parts': {'name', 'share'},
    'budget.rows': {'share', 'ann', 'ann_near', 'sharpe', 'mdd', 'mdd_worst', 'mdd_best', 'crash_2015', 'y2018',
                    'y2022', 'worst_12m', 'year_worst', 'shock'},
    'forward': {'accounts', 'note'},
    'forward.accounts': {'name', 'start', 'd', 'ex', 'nav', 'pool'},
}


def _valid_size_stress(block):
    def numeric(v):
        return type(v) in (int, float) and isfinite(v)

    shares = list(range(40, 101, 5))
    if not isinstance(block, dict) or set(block) != INSIGHT_FIELDS['sizeStress']:
        return False
    if block['share'] != 65 or block['paths'] != 20 or block['shares'] != shares:
        return False
    if not all(numeric(block[k]) for k in ('gain', 'loss', 'improved')) or not 0 <= block['improved'] <= 20:
        return False
    if not isinstance(block['period'], list) or len(block['period']) != 2 or not isinstance(block['note'], str):
        return False
    if not all(isinstance(s, str) and re.fullmatch(r'\d{4}-\d\d-\d\d', s) for s in block['period']):
        return False
    rows = block['rows']
    if not isinstance(rows, list) or len(rows) != 3:
        return False
    for row, name in zip(rows, ('原规则', '提高市值门槛', '等量随机剔除')):
        if not isinstance(row, dict) or set(row) != INSIGHT_FIELDS['sizeStress.rows'] or row['name'] != name:
            return False
        if not all(numeric(row[k]) for k in ('ann', 'mdd', 'mdd_worst')) or not -100 <= row['mdd_worst'] <= row['mdd'] <= 0:
            return False
        line = row['worstSeries']
        if not isinstance(line, list) or len(line) != len(shares) or not all(numeric(v) and -100 <= v <= 0 for v in line):
            return False
        if line[5] != row['mdd_worst'] or row['cap25'] not in shares or row['cap30'] not in shares or row['cap25'] > row['cap30']:
            return False
    return (abs(rows[1]['mdd'] - rows[0]['mdd'] - block['gain']) < .016 and
            abs(rows[0]['ann'] - rows[1]['ann'] - block['loss']) < .016)


def valid_cash_review(block):
    """核对冻结的三条账户曲线和 59 个启动月。仅允许日期及汇总数值。"""
    curves = {'standard': (25.86, -29.00), 'stress': (22.29, -31.54), 'benchmark': (5.01, -45.82)}
    if not isinstance(block, dict) or set(block) != {'dates', 'starts', *curves}:
        return False
    dates, starts = block['dates'], block['starts']
    if not isinstance(dates, list) or len(dates) != 1656 or not isinstance(starts, list) or len(starts) != 59:
        return False
    try:
        days = [date.fromisoformat(x) for x in dates]
    except (ValueError, TypeError):
        return False
    if (days != sorted(set(days)) or dates != [x.isoformat() for x in days]
            or dates[0] != '2020-01-02' or dates[-1] != '2026-11-04' or '2022-09-02' not in dates):
        return False
    for key, expected in curves.items():
        values = block[key]
        if not isinstance(values, list) or len(values) != len(days):
            return False
        peak, draw = 1., 0.
        for day, value in zip(dates, values):
            if key == 'benchmark' and day == '2022-09-02':
                if value is not None:
                    return False
                continue
            if type(value) not in (float, int) or not 0 < value < 20:
                return False
            peak = max(peak, value)
            draw = min(draw, value / peak - 1)
        annual = values[-1] ** (365.25 / ((days[-1] - days[0]).days + 1)) - 1
        if (round(100 * annual, 2), round(100 * draw, 2)) != expected:
            return False
    tests = ('full10', 'full20', 'first10', 'first20')
    passes = []
    for i, row in enumerate(starts):
        if not isinstance(row, dict) or set(row) != {'month', *tests}:
            return False
        if row['month'] != f'{2020 + i // 12}-{1 + i % 12:02d}':
            return False
        hits = []
        for k in tests:
            pair = row[k]
            if (not isinstance(pair, list) or len(pair) != 2 or any(type(v) not in (float, int) for v in pair)
                    or not -100 < pair[0] < 500 or not -100 < pair[1] <= 0):
                return False
            hits.append(pair[0] >= 20 and pair[1] >= -30)
        passes.append(hits)
    return [sum(col) for col in zip(*passes)] == [49, 18, 37, 35] and [all(x) for x in passes] == [False]*42 + [True]*17


def valid_execution(block):
    """资金时序只接受固定的四组对照和两个窗口。禁止自由文本、逐股和逐账户数据。"""
    if not isinstance(block, dict) or set(block) != {'start', 'end', 'recentStart', 'models', 'rows'}:
        return False
    try:
        labels = [block[k] for k in ('start', 'recentStart', 'end')]
        stamps = [date.fromisoformat(x) for x in labels]
    except (ValueError, TypeError):
        return False
    if labels != [d.isoformat() for d in stamps] or not stamps[0] < stamps[1] < stamps[2]:
        return False
    size, rows = block['models'], block['rows']
    if type(size) is not int or size != 5 or not isinstance(rows, list) or len(rows) != 8:
        return False
    limits = {'annual': (-100, 500), 'loss': (0, 100), 'exposure': (0, 100), 'sharpe': (-10, 10),
              'calmar': (-30, 30), 'worstYear': (-100, 500), 'passCount': (0, size)}
    expected = [(m, b) for m in ('same', 'previous', 'next', 'fixed') for b in (65, 100)]
    for row, pair in zip(rows, expected):
        if not isinstance(row, dict) or set(row) != {'method', 'budget', 'full', 'recent', 'both'}:
            return False
        if (row['method'], row['budget']) != pair or type(row['budget']) is not int:
            return False
        for window in ('full', 'recent'):
            stats = row[window]
            if not isinstance(stats, dict) or set(stats) != set(limits) or type(stats['passCount']) is not int:
                return False
            for key, (lo, hi) in limits.items():
                v = stats[key]
                if type(v) not in (int, float) or not lo <= v <= hi or round(v, 2) != v:
                    return False
        a, b = row['full']['passCount'], row['recent']['passCount']
        if type(row['both']) is not int or not max(0, a + b - size) <= row['both'] <= min(a, b):
            return False
    return True


def check_insight(model, html, problems):
    """选股模型「股票放多少 / 收益从哪来 / 前瞻记录」：字段白名单，只放聚合数字和白话名称。"""
    block = ((model or {}).get('models') or {}).get('insight')
    if not block:
        return
    for id_ in ('m_budget', 'm_attr', 'm_fwd', 'c_budget', 'c_attr_blocks', 'c_attr_styles', 'c_fwd'):
        if f'id="{id_}"' not in html:
            problems.append(f'首页缺少 {id_}')
    if 'sizeStress' in block:
        if not _valid_size_stress(block['sizeStress']):
            problems.append('市值压力对照数据不完整或不一致')
        for part in ('m_size_stress', 'c_size_stress', 'm_size_stress_tb'):
            if f'id="{part}"' not in html:
                problems.append(f'首页缺少 {part}')
    for path, allowed in INSIGHT_FIELDS.items():
        node, *rest = [block] if not path else [block] + path.split('.')
        for key in rest:
            node = node.get(key) if isinstance(node, dict) else None
        rows = node if isinstance(node, list) else [node]
        if any(isinstance(r, dict) and set(r) - allowed for r in rows):
            problems.append(f'模型拆解含多余字段（{path or "顶层"}）')
    text = normalize('\n'.join([*lab_strings({k: v for k, v in block.items() if k != 'forward'})]
                               + [a.get('name', '') for a in (block.get('forward') or {}).get('accounts') or []]
                               + [(block.get('forward') or {}).get('note', '')]))
    for label, pattern in LAB_FORBIDDEN.items():
        if re.search(pattern, text, re.I):
            problems.append(f'模型拆解含禁用内容（{label}）')
    if re.search(BEST_INTERNAL, text):
        problems.append('模型拆解含内部实验编号')


def check_script(html, label, problems):
    scripts = re.findall(r'<script>(.*?)</script>', html, re.S)
    if not scripts:
        problems.append(f'{label} 缺少内联脚本')
        return
    for script in scripts:
        run = subprocess.run(['node', '--check', '-'], input=script.encode(), capture_output=True)
        if run.returncode:
            problems.append(f'{label} 脚本语法错误')


def check_style_data(style, problems):
    """仅检查风格收益的数据。"""
    code = LAB_FORBIDDEN['证券代码']
    path = r'[A-Za-z]:[\\/]|\\\\|(?:^|[\s=:(])(?:~|[\w.-]+)?[/\\][\w.-]+'
    if any(re.search(code, normalize(value)) for value in lab_strings(style)) or re.search(
        r'(?:\[|:|,)\d{6}(?=[,}\]])', json.dumps(style, separators=(',', ':'))
    ):
        problems.append('风格因子收益含六位证券代码')
    if any(re.search(path, normalize(value)) for value in lab_strings(style)):
        problems.append('风格因子收益含路径')


def check_pages(html, name, problems):
    """报头里的站内页签：每日复盘、研究看板和两张加密页都要有入口，研究看板不能再只是目录末尾的一个小链接。"""
    nav = re.search(r'<nav\b[^>]*\bclass="pages"[^>]*>(.*?)</nav>', html, re.S)
    if not nav:
        problems.append(name + '缺少站内页签')
        return
    for href in ('./', 'lab.html', 'vault.html', 'desk.html'):
        if f'href="{href}"' not in nav[1]:
            problems.append(f'{name}的站内页签缺 {href}')
    if nav[1].count('aria-current="page"') != 1:
        problems.append(name + '的站内页签要正好标出一个当前页')


def check_lab_artifacts(index, problems):
    model = re.search(r'<section\b[^>]*\bid="model_sec"[^>]*>(.*?)</section>', index, re.S)
    home = model[1].partition('<div id="m_lab"')[2] if model else ''
    for id_ in ('m_lab_strategies', 'm_lab_annual_table', 'm_lab_chart', 'm_lab_accounts',
                'm_lab_models', 'm_lab_factors'):
        if f'id="{id_}"' not in home:
            problems.append(f'首页研究板块缺 {id_}')
    if '<a class="vault-link" href="lab.html"><b>完整研究看板 →</b></a>' not in home:
        problems.append('选股模型缺少完整研究看板链接')
    if '<!--__LAB_' in home:
        problems.append('首页研究数据没有进入构建产物')
    nav = re.search(r'<nav\b[^>]*\bid="toc"[^>]*>(.*?)</nav>', index, re.S)
    check_pages(index, '首页', problems)
    if not nav or 'href="#model_sec"' not in nav[1]:
        problems.append('首页模型导航配置错误')
    try:
        html = (SITE / 'lab.html').read_text(encoding='utf-8')
        payload = json.loads((SITE / 'lab.json').read_text(encoding='utf-8'))
        if html != (ROOT / 'scripts/lab.html').read_text(encoding='utf-8'):
            problems.append('lab.html 与构建模板不一致')
        if not re.search(r"""fetch\(\s*['"]\./lab\.json['"]\s*\)""", html):
            problems.append('lab.html 缺少数据加载入口')
        if 'href="#ten-stock-review"' not in html or '<section id="ten-stock-review">' not in html:
            problems.append('研究页缺少十只策略复核或其导航入口')
        for id_ in ('annual-chart', 'annual-table', 'annual-picker', 'model-table', 'model-picker'):
            if f'id="{id_}"' not in html:
                problems.append('lab.html 缺少模型或逐年收益控件')
        validate_lab(payload)
        problems.extend(check_lab(html, payload, home))
        check_pages(html, '研究页', problems)
        check_script(html, 'lab.html', problems)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        # 不回显输入值，避免在失败日志中暴露私有数据。
        problems.append('研究产物缺失、不可读取或字段校验失败（' + type(exc).__name__ + '）')


def check_desk(index, problems, html=None):
    """研究台账是加密页：站内只放静态壳，密文 desk.json 部署时从 vault 分支取。壳里不能带台账内容；首页导航要有入口。"""
    nav = re.search(r'<nav\b[^>]*\bid="toc"[^>]*>(.*?)</nav>', index, re.S)
    if not nav or 'href="desk.html"' not in nav[1]:
        problems.append('首页导航缺少研究台账入口')
    if html is None:
        try:
            html = (SITE / 'desk.html').read_text(encoding='utf-8')
        except OSError:
            problems.append('缺少 desk.html')
            return
        if html != (ROOT / 'scripts/desk.html').read_text(encoding='utf-8'):
            problems.append('desk.html 与构建模板不一致')
    if "fetch('desk.json" not in html or 'crypto.subtle.decrypt' not in html:
        problems.append('desk.html 缺少解密入口')
    if 'id="wb-data"' in html or len(html.encode('utf-8')) > 40_000:
        problems.append('desk.html 只能是壳，不能带台账内容')
    check_script(html, 'desk.html', problems)


def main():
    D = json.loads((SITE / 'data.json').read_text(encoding='utf-8'))
    problems = []
    for k in ('asof', 'today', 'indices', 'sent_series', 'x'):
        if not D.get(k):
            problems.append(f'缺 {k}')
    X = D.get('x') or {}
    check_style_data(X.get('style_returns'), problems)
    for k in ('plays', 'feel', 'sectors', 'sayings', 'four'):
        if not X.get(k):
            problems.append(f'判断块 {k} 为空')
    if X.get('errors'):
        # 单块出错只影响那一块，页面还能用：提示但不拦截
        print('[WARN] 判断块出错：', X['errors'])
    # 报错原文只留在采集日志里，公开页只说哪一步没取到
    if any(set(s) - {'step', 'ok'} for s in (D.get('collect') or {}).get('steps') or []) or any(set(e) - {'block'} for e in X.get('errors') or []):
        problems.append('公开页的数据健康里带了报错原文')
    for r in D.get('freshness') or []:
        if (r.get('lag') or 0) >= 2:
            print(f"[WARN] {r['name']} 停在 {r['date']}，比行情日晚 {r['lag']} 个交易日")
    html = (SITE / 'index.html').read_text(encoding='utf-8')
    if '/*__DATA__*/null' in html:
        problems.append('数据没有嵌进页面')
    if (ROOT / 'data' / 'factor_research.json').exists():
        research = D.get('factor_research')
        if not research or not research.get('batches') or not research.get('overview') or 'research_comparison' not in html:
            problems.append('Agent 因子研究没有进入构建产物')
        elif any(re.search(p, json.dumps(research, ensure_ascii=False), re.I) for p in (
            r'(?<![A-Za-z])[A-Za-z]:[\\/]', r'\b\d{6}\.(SH|SZ|BJ|XSHG|XSHE)\b',
            r'\b(sh|sz|bj)\d{6}\b', r'COSMOS_\d+', r'QA2_\d+', r'sk-[A-Za-z0-9]{8,}',
            r'5070|GPU|CUDA|tokens|\bHTTP\b|断点|重放|worker|supervisor')):
            problems.append('Agent 研究产物没有脱敏')
    check_script(html, 'index.html', problems)
    check_best(D.get('model'), html, problems)
    check_factor_audit(D.get('model'), html, problems)
    check_formula_recalc(D.get('model'), html, problems)
    check_insight(D.get('model'), html, problems)
    account = D.get('cashReview')
    if not valid_cash_review(account):
        problems.append('十万元融资重排的净值、回撤、启动月份或公开字段异常')
    elif (account != json.loads((ROOT / 'data' / 'cash_review.json').read_text(encoding='utf-8'))
          or '"cashReview":' + json.dumps(account, separators=(',', ':')) not in html):
        problems.append('十万元融资重排的页面数据与源文件不符')
    for name in ('m_cash', 'c_cash', 'm_cash_stats', 'm_cash_years', 'm_cash_launch', 'm_cash_compare'):
        if f'id="{name}"' not in html:
            problems.append(f'首页缺少 {name}')
    if not valid_execution(D.get('executionReview')):
        problems.append('成交时序对照数据缺失、字段越界或计数不一致')
    for name in ('m_execution', 'm_execution_plot', 'm_execution_table', 'm_execution_controls'):
        if f'id="{name}"' not in html:
            problems.append(f'首页缺少 {name}')
    check_lab_artifacts(html, problems)
    check_desk(html, problems)
    for p in problems:
        print('[FAIL]', p)
    print('自检', '不通过' if problems else '通过', D.get('asof'))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
