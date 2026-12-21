"""Windows. Python -B build/singlecpu/check.py. Only isolated child pins itself."""
from pathlib import Path
from time import perf_counter, process_time
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import ctypes as c
import os, sys, json, subprocess, platform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / 'src'


def pin():
    kernel = c.WinDLL("kernel32", use_last_error=True)
    self_handle = c.c_void_p(-1)
    current, system = c.c_size_t(), c.c_size_t()
    get = kernel.GetProcessAffinityMask
    assert get(self_handle, c.byref(current), c.byref(system))
    mask = 1 << (current.value.bit_length()-1)
    assert kernel.SetProcessAffinityMask(self_handle, c.c_size_t(mask))
    assert get(self_handle, c.byref(current), c.byref(system))
    assert current.value == mask
    return mask.bit_length()-1


def memory():
    class Mem(c.Structure):
        _fields_ = [('cb', c.c_ulong), ('faults', c.c_ulong)] + [
            ('i'+str(i), c.c_size_t) for i in range(8)]
    m = Mem()
    m.cb = c.sizeof(m)
    assert c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), c.byref(m), m.cb)
    return m.i0 / (1<<20), m.i7 / (1<<20)


def child(folder):
    cpu = pin()
    sys.path.insert(0, str(folder))
    cfg = json.loads(input())
    t, tc = perf_counter(), process_time()
    import submission
    agents = {}
    for role, seeds in cfg:
        agent = submission.Agent(str(folder))
        agent.reset(seeds, role)
        agents[role] = agent
    load = [perf_counter()-t, process_time()-tc]
    assert Path(submission.__file__).resolve().parent == folder
    calls = []
    for step in range(400):
        states = json.loads(input())
        outputs = [[], []]
        for role, agent in agents.items():
            t, tc = perf_counter(), process_time()
            outputs[role] = agent.act_batch(states)
            calls.append([perf_counter()-t, process_time()-tc, step, role])
            assert len(outputs[role]) == 16 and all(type(a) is int and 0 <= a < 6 for a in outputs[role])
        print(json.dumps(outputs), flush=True)
    assert 'jax' not in sys.modules and pin() == cpu
    peak, page = memory()
    stats = dict(logical_cpu=cpu, peak_working_set_mib=peak, peak_pagefile_mib=page, calls=len(calls))
    for i, label in enumerate(('wall','cpu')):
        longest = max(calls, key=lambda a: a[i])
        stats[label] = dict(load=load[i],batch=longest[i],step=longest[2],role=longest[3],condition=sum(v[i] for v in calls))
    print(json.dumps(stats), flush=True)


def run():
    sys.path.insert(0, str(SRC))
    from cold import file_hash, ZIP, LIMITS, N, HORIZON
    from freeze import manifest
    import numpy as np
    from arena.engine import Engine
    from policy_lib import greedy
    assert N == 16 and HORIZON == 400
    archive_hash = file_hash(ZIP)
    hashes = dict(line.split() for line in (ROOT/'logs/manifest.txt').read_text(encoding='utf-8-sig').splitlines())
    assert hashes.pop('oj.zip') == archive_hash
    script = Path(__file__).resolve()
    report = dict(archive_sha256=archive_hash, script_sha256=file_hash(script), python=platform.python_version(), numpy=np.__version__, rows=[])
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with TemporaryDirectory(prefix='singlecpu-') as tmp:
        folder = Path(tmp).resolve()
        with ZipFile(ZIP) as z:
            assert sorted(z.namelist()) == manifest()
            z.extractall(folder)
        assert all(file_hash(folder/f)==h for f,h in hashes.items())
        for suite, key in [('fresh','max_batch_seconds'), ('independent','act_seconds')]:
            path = ROOT / 'logs' / (suite + '.json')
            data = json.loads(path.read_bytes())
            rows = data['rows'] if suite=='fresh' else data['versions']['v5']['rows']
            row = max(rows, key=lambda r: r[key])
            spec = next(m for m in data['maps'] if m['id']==row['map'])
            engine = Engine(spec)
            obs = engine.reset(row)
            roles = (0,1) if row['role']==-1 else (row['role'],)
            cfg = [[i,row['seeds'+str(i)]] for i in roles]
            totals = np.zeros(N)
            if len(roles)==1:
                assert row['partner']=='balanced'
                other = 1-roles[0]
                rngs = [np.random.default_rng(s) for s in row['seeds'+str(other)]]
            print('Starting', row['map'], flush=True)
            with subprocess.Popen([sys.executable,'-I','-B',str(script),str(folder)], cwd=folder, env=env,
                                  text=True, stdout=subprocess.PIPE,stdin=subprocess.PIPE) as p:
                print(json.dumps(cfg), file=p.stdin, flush=True)
                for step in range(HORIZON):
                    print(json.dumps(obs), file=p.stdin, flush=True)
                    actions = json.loads(p.stdout.readline())
                    if len(roles)==1:
                        actions[other] = [greedy(o,other,r,'balanced') for o,r in zip(obs,rngs)]
                    obs, rewards, _ = engine.step(*actions)
                    totals += rewards
                stats = json.loads(p.stdout.readline())
                assert p.wait() == 0
            assert totals.tolist() == row['orders'], (totals,row['orders'])
            stats.update(suite=suite,source_sha256=file_hash(path),key=key,map=row['map'],role=row['role'],
                         partner=row['partner'],orders=row['orders'],original_seconds=row[key],
                         alerts=[k for k,v in LIMITS.items() if stats['wall'][k]>v])
            report['rows'].append(stats)
            print(stats, flush=True)
    assert file_hash(ZIP)==archive_hash
    (HERE/'results.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf8')


if __name__=='__main__':
    if len(sys.argv)==2:
        child(Path(sys.argv[1]))
    else:
        run()
