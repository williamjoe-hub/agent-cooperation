"""Paired tests for the public split stove. Each process loads V19 once."""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'lab4-v19'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'build')]
# agents19 prepends its V18 baseline to sys.path. Import V19 first.
from submission import Agent, Episode
from agents19 import P12, actor, layout, kitchen, initial, step, encode, decode
import bridge20

BASE = Episode.act
assert Path(BASE.__code__.co_filename).resolve() == ROOT / 'src' / 'submission.py'
AGENT = None
SCREEN = ('pg0', 'dev0', 'prior', 'last0', 'newpg', 'oak', 'steel', 'drift',
          'cedar', 'sky', 'moss', 'sous')
CHECK = ('adjusted', 'holdout', 'updated', 'epoch', 'inverse', 'former',
         'prior', 'pg0', 'dev0', 'newpg', 'last0')


def candidate(e, obs):
    return BASE(e, obs) if e.active else bridge20.choose(e, obs, BASE)


def peer(p, seeds, i):
    if p == 'former':
        sys.path.insert(0, str(P12 / 'build/drift12'))
        import fixed
        fixed.D = ROOT / 'build/validation'
        return fixed.Fixed('adjusted', 3, seeds, i)
    return actor(p, '3', seeds, i)


def run(job):
    global AGENT
    name, seeds = job
    if AGENT is None:
        AGENT = Agent(ROOT / 'src')
    spec = layout('3')
    k = kitchen(initial(spec, 1))
    rows = []
    for mode, policy in enumerate((BASE, candidate)):
        Episode.act = policy
        for i in (0, 1):
            AGENT.reset(seeds, i)
            other = peer(name, [s + 102 - i for s in seeds], 1 - i)
            obs = [initial(spec, s) for s in seeds]
            # Test the slower side only, with both interaction orders.
            if i:
                for o in obs:
                    o['players'].reverse()
            states = [encode(k, o) for o in obs]
            logs = [dict(map='3', peer=name, mode=mode, role=i, side=0,
                         seed=s, scores=0, own=0, ready=0, flips=0) for s in seeds]
            for t in range(400):
                own, mate = AGENT.act_batch(obs), other.act_batch(obs)
                for j, x in enumerate(states):
                    pair = (mate[j], own[j]) if i else (own[j], mate[j])
                    y, r = step(k, x, *pair)
                    states[j] = y
                    obs[j] = decode(k, y, t + 1)
                    row = logs[j]
                    memory = getattr(AGENT.sessions[j], 'stoves20', None)
                    if memory and memory.mode:
                        row['changes'] = row.get('changes', 0) + 1
                    row['scores'] += r
                    row['own'] += int(x[i+2] == 9 and y[i+2] == 1 and r)
                    row['ready'] += int(min(x[4]) == 0)
                    row['flips'] += int(y[3-i] != x[3-i])
            rows.extend(logs)
    print(name, [sum(v['scores'] for v in rows if v['mode'] == m) for m in (0, 1)], flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('suite', choices=('gate', 'confirmation'))
    parser.add_argument('--output')
    args = parser.parse_args()
    peers, seed, n = (SCREEN, 318851, 7) if args.suite == 'gate' else (CHECK, 6427831, 10)
    seeds = [seed + 147 + 2 * j for j in range(n)]
    with ProcessPoolExecutor(2) as pool:
        runs = pool.map(run, [(name, seeds) for name in peers])
        rows = [r for run in runs for r in run]
    (HERE / (args.output or (args.suite + '.json'))).write_text(json.dumps(rows))
