"""Summarize paired orders on the slower side of the public asymmetric map."""
import json
import sys
from pathlib import Path
from statistics import stdev


def family(peer):
    if peer in ('pg0', 'dev0', 'newpg', 'prior', 'last0'):
        return 'development-PG'
    if peer in ('adjusted', 'updated', 'holdout', 'epoch', 'inverse', 'former'):
        return 'other-PG'
    return 'imitation'


def summarize(name):
    rows = json.loads(Path(__file__).with_name(name + '.json').read_text())
    modes = sorted({row['mode'] for row in rows})
    assert len(modes) == 2
    data = {}
    for row in rows:
        key = (row['peer'], row['role'], row['seed'])
        pair = data.setdefault(key, {})
        assert row['mode'] not in pair
        pair[row['mode']] = row
    print(name, 'group pairs baseline candidate delta mean paired_SE wins ties losses active')
    groups = ['all', 'other-PG', 'development-PG', 'imitation'] + sorted({v['peer'] for v in rows})
    for group in groups:
        pairs = [v for (peer, _, _), v in data.items() if group in ('all', peer, family(peer))]
        n = len(pairs)
        if not n:
            continue
        left = [v[modes[0]]['scores'] for v in pairs]
        right = [v[modes[1]]['scores'] for v in pairs]
        active = sum(v[modes[1]].get('changes', 0) > 0 for v in pairs)
        delta = [b - a for a, b in zip(left, right)]
        print(name, group, n, sum(left), sum(right), sum(delta), round(sum(delta) / n, 3),
              round(stdev(delta) / n ** .5, 3), sum(v > 0 for v in delta),
              delta.count(0), sum(v < 0 for v in delta), active)


if __name__ == '__main__':
    for name in sys.argv[1:] or ('gate', 'confirmation'):
        summarize(name)
