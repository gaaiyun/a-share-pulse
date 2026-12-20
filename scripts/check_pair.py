"""校验双账户公开快照。发布只接受独立分支上的一个普通文件。"""
import argparse
import json
import re
import subprocess
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path


OPENED = '2026-12-20'
KEYS = {'version', 'opened', 'dates', 'original', 'reranked', 'firstSignal'}
LIMIT = 512 * 1024


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('重复字段')
    return obj


def checked(raw, today=None):
    """核对开户日、估值日与人民币金额，只返回约定的六个字段。"""
    if len(raw) > LIMIT:
        raise ValueError('快照过大')
    data = json.loads(raw.decode('utf-8'), object_pairs_hook=unique_object, parse_float=Decimal)
    if (not isinstance(data, dict) or set(data) != KEYS or type(data['version']) is not int
            or data['version'] != 1 or data['opened'] != OPENED):
        raise ValueError('快照版本、开户日或字段异常')
    today = today or datetime.now(timezone(timedelta(hours=8))).date()

    def day(s):
        if not isinstance(s, str) or not re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}', s):
            raise ValueError('日期格式异常')
        if s < OPENED or date.fromisoformat(s) > today:
            raise ValueError('日期越界')
        return s

    first = data['firstSignal']
    if first is not None:
        day(first)
    dates, a, b = data['dates'], data['original'], data['reranked']
    if not all(isinstance(row, list) for row in (dates, a, b)) or not len(dates) == len(a) == len(b):
        raise ValueError('两账户估值日不一致')
    previous = OPENED
    for d in dates:
        if day(d) <= previous:
            raise ValueError('估值日未递增')
        previous = d

    def yuan(value, d):
        if type(value) not in (int, Decimal) or not 0 < value <= 90071992547409:
            raise ValueError('资产金额异常')
        if isinstance(value, Decimal) and value.as_tuple().exponent < -2:
            raise ValueError('资产金额精度超过分')
        if (not first or d <= first) and value != 100000:
            raise ValueError('锁单前账户资产变化')
        if Decimal(str(float(value))) != value:
            raise ValueError('资产金额无法准确显示')
        return int(value) if int(value) == value else float(value)

    return dict(version=1, opened=OPENED, dates=dates, firstSignal=first,
                original=[yuan(v, d) for v, d in zip(a, dates)],
                reranked=[yuan(v, d) for v, d in zip(b, dates)])


def branch_snapshot():
    def git(*args):
        return subprocess.check_output(['git', *args])

    tree = git('ls-tree', '-z', 'FETCH_HEAD')
    if not re.fullmatch(rb'100644 blob [0-9a-f]{40,64}\tpair\.json\x00', tree):
        raise ValueError('分支应只含根目录的普通快照文件')
    if int(git('cat-file', '-s', 'FETCH_HEAD:pair.json')) > LIMIT:
        raise ValueError('快照过大')
    return git('cat-file', 'blob', 'FETCH_HEAD:pair.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', nargs='?', type=Path, help='本地快照，只检查')
    parser.add_argument('--install', action='store_true', help='部署时读取已拉取的独立分支')
    args = parser.parse_args()
    if (args.path is None) != args.install:
        parser.error('指定本地快照或使用 --install')
    try:
        snapshot = checked(branch_snapshot() if args.install else args.path.read_bytes())
        if args.install:
            root = Path(__file__).resolve().parents[1]
            staging = root / '.pair-staging.json'
            with staging.open('x', encoding='utf-8') as f:
                json.dump(snapshot, f, separators=(',', ':'), allow_nan=False)
            staging.replace(root / 'site' / 'pair.json')
    except (OSError, ValueError, InvalidOperation, subprocess.CalledProcessError):
        raise SystemExit('双账户快照不可用，跳过本次更新。') from None
    print('双账户公开字段校验通过，估值日数', len(snapshot['dates']))


if __name__ == '__main__':
    main()
