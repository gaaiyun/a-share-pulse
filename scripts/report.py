"""每次采集后的运行摘要：写到 Actions 的运行页（GITHUB_STEP_SUMMARY），有问题的地方同时打成告警。

    python scripts/report.py

只读 data/last_collect.json 和 site/data.json，不改任何文件；本机运行就把摘要打印出来。
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STALE = 2          # 比行情日晚两个交易日以上算落后；两融、ETF 份额按惯例晚一天，不算


def render(log, data):
    """返回 (摘要 markdown, 告警列表)。"""
    log, data = log or {}, data or {}
    steps = log.get('steps') or []
    bad = [s for s in steps if not s.get('ok')]
    stale = [r for r in data.get('freshness') or [] if (r.get('lag') or 0) >= STALE]
    errs = (data.get('x') or {}).get('errors') or []

    def one(text):
        return ' '.join(str(text).split())[:200]

    md = [f"### 采集 {log.get('date', '—')} · {log.get('wave', '—')}",
          f"{log.get('at', '—')}（北京时间）：{log.get('total', len(steps))} 步里 {log.get('ok', len(steps) - len(bad))} 步取到了数据，页面数据日 {data.get('asof', '—')}。", '']
    if steps:
        md += ['| 步骤 | 结果 | 说明 |', '|---|---|---|']
        md += [f"| {s.get('step')} | {'取到' if s.get('ok') else '没取到'} | {'' if s.get('ok') else one(s.get('err', ''))} |" for s in steps]
        md.append('')
    if stale:
        md += ['落后的数据（页面上沿用的是旧值）：', '', '| 数据 | 最新到 | 晚几个交易日 |', '|---|---|---|']
        md += [f"| {r['name']} | {r['date']} | {r['lag']} |" for r in stale]
    else:
        md.append('各项数据都跟上了行情日。')
    if errs:
        md += ['', '没算出来的判断块：' + '、'.join(e.get('block', '?') for e in errs)]
    warns = [f"采集「{s.get('step')}」没取到：{one(s.get('err', ''))}" for s in bad]
    warns += [f"{r['name']} 停在 {r['date']}，比行情日晚 {r['lag']} 个交易日" for r in stale]
    warns += [f"判断块「{e.get('block', '?')}」没算出来" for e in errs]
    return '\n'.join(md) + '\n', warns


def _load(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def main():
    md, warns = render(_load(ROOT / 'data' / 'last_collect.json'), _load(ROOT / 'site' / 'data.json'))
    out = os.environ.get('GITHUB_STEP_SUMMARY')
    if out:
        with open(out, 'a', encoding='utf-8') as f:
            f.write(md)
    else:
        sys.stdout.reconfigure(encoding='utf-8')
        print(md)
    for w in warns:
        print(f'::warning::{w}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
