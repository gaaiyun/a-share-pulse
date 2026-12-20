"""双账户接口只用合成估值，分支读取与浏览器请求均不联网。"""
import json
import shutil
import subprocess
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import check_pair  # noqa: E402


EMPTY = dict(version=1, opened='2026-12-20', dates=[], firstSignal=None, original=[], reranked=[])
ACTIVE = dict(EMPTY, firstSignal='2026-12-21',
              dates=['2026-12-21', '2026-12-22', '2026-12-23', '2026-12-24'],
              original=[100000, 100000, 110000, 99000], reranked=[100000, 100000, 99000.25, 100001.25])
TODAY = date(2026, 12, 25)


def validate(snapshot):
    return check_pair.checked(json.dumps(snapshot).encode(), today=TODAY)


class TestPair(unittest.TestCase):
    def test_start_and_mark(self):
        for sample in [EMPTY, dict(EMPTY, firstSignal='2026-12-21'), ACTIVE,
                       dict(EMPTY, dates=['2026-12-21'], original=[100000], reranked=[100000])]:
            self.assertEqual(validate(sample), sample)

    def test_rejects_bad_fields_and_dates(self):
        for fields in [dict(version=True), dict(version=2), dict(opened='2026-12-19'),
                       dict(holdings=[]), dict(dates=['2026-12-21']), dict(original=[]),
                       dict(firstSignal=None), dict(firstSignal='2026-12-18'), dict(firstSignal='2026-12-23'),
                       dict(firstSignal='20261221'), dict(firstSignal='2026-12-26')]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validate(dict(ACTIVE, **fields))
        for last in ('2026-12-20', '2026-12-23', '2026-12-32', '2026-12-26', None):
            with self.subTest(last=last), self.assertRaises(ValueError):
                validate(dict(ACTIVE, dates=ACTIVE['dates'][:-1] + [last]))

    def test_rejects_bad_amounts_and_damaged_input(self):
        for value in (None, '123', True, {}, 0, -1, 100.003, float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate(dict(ACTIVE, reranked=ACTIVE['reranked'][:-1] + [value]))
        for raw in (b'{', b'{"version":1,' + json.dumps(EMPTY).encode()[1:], b' ' * (check_pair.LIMIT + 1)):
            with self.assertRaises(ValueError):
                check_pair.checked(raw, TODAY)

    def test_branch_allows_only_one_regular_file(self):
        tree = b'100644 blob ' + b'0' * 40 + b'\tpair.json\x00'
        raw = json.dumps(EMPTY).encode()
        with patch.object(subprocess, 'check_output', side_effect=[tree, str(len(raw)), raw]):
            self.assertEqual(check_pair.branch_snapshot(), raw)
        for bad in (tree.replace(b'100644', b'120000'), tree + tree, tree.replace(b'pair.json', b'other.json')):
            with patch.object(subprocess, 'check_output', return_value=bad), self.assertRaises(ValueError):
                check_pair.branch_snapshot()

    @unittest.skipUnless(shutil.which('node'), '需要 Node.js')
    def test_dashboard_states(self):
        html = (ROOT / 'scripts' / 'template.html').read_text(encoding='utf-8')
        script = html[html.index('let pairSeries'):html.index('let liveDrawn')]
        fixture = f'const empty = {json.dumps(EMPTY)}, active = {json.dumps(ACTIVE)};\n'
        js = r"""
const assert = require('node:assert/strict'), D = {asof:'2026-12-25'}, ui = {};
const $ = key => ui[key] ??= {classList:{toggle(){}}, replaceChildren(...rows){this.rows = rows;}};
const h = (tag, attrs, ...cells) => cells.flat(Infinity), fx = (v,n) => v.toFixed(n), pct = v => v.toFixed(2);
const css = s => s, yearAxis = dates => dates, line = (name, values) => values;
let plot, source = empty;
const mk = (id, options) => { plot = options; };
const fetch = async url => { assert.equal(url, 'pair.json'); return {ok:true, json:async () => source}; };
Date.now = () => Date.parse('2026-12-25T10:00Z');
(async () => {
  await loadPair();
  assert.match($('m_pair_status').textContent, /等待首次信号/);
  assert.equal($('m_pair_stats').rows.length, 1);
  assert.equal($('m_pair_plot').hidden, true);
  source = {...active, original:Array(4).fill(100000), reranked:Array(4).fill(100000)};
  await loadPair();
  assert.match($('m_pair_status').textContent, /已锁定/);
  assert.equal(plot, undefined);
  source = active;
  await loadPair();
  assert.match($('m_pair_status').textContent, /多 1001.25 元/);
  assert.match($('m_pair_lag').textContent, /待更新/);
  assert.deepEqual(plot.xAxis, active.dates.slice(1));
  assert.deepEqual(plot.series[0], [1, 1.1, .99]);
  assert.equal(plot.series.length, 2);
  assert.equal($('m_pair_stats').rows[1][1], '-1.00');
  assert.equal($('m_pair_stats').rows[2][1], '-10.00');
  for (const broken of [{...active, extra:1}, {...active, firstSignal:null}, {...active, original:[]}, null]) {
    source = broken;
    await loadPair();
    assert.equal($('m_pair_values').hidden, true);
    assert.match($('m_pair_status').textContent, /无法读取/);
  }
})().catch(err => {console.error(err); process.exitCode = 1;});
"""
        subprocess.run(['node', '-'], input=(fixture + script + js).encode(), check=True)
