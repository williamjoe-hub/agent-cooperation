"""Compare full-batch wall time and CPU time. The trace covers both cooks at each step."""
from pathlib import Path
import json,sys,hashlib
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())['summary']
def key(d):
    return tuple(d[x]for x in ('j','partner','role','n','public_table'))
def summary(var):
    return {key(x):x for x in map(read,(D/'expense').glob('*.json')) if x['variant']==var}
def side(d):
    return dict(variant=d['variant'],lazy=d.get('lazy',False),cost=d['total']['wall_seconds'],cpu=d['total']['cpu_seconds'],
        post=d['post']['wall_seconds'],post_cpu=d['post']['cpu_seconds'],peak=d['total']['peak_wall'],t=d['total']['peak_wall_step'],
        post_peak=d['post']['peak_wall'],post_t=d['post']['peak_wall_step'],commit=d['memory_MiB']['peak_commit'])
def compare(a,b):
    assert a['start_mismatch']==b['start_mismatch']
    assert a['trace']==b['trace'] and a['scores']==b['scores'],(key(a),a['scores'],b['scores'])
    return dict(j=a['j'],role=a['role'],partner=a['partner'],n=a['n'],family=a['family'],total_orders=sum(a['scores']),
                sha256=a['trace'],first=side(a),second=side(b))
def main():
    prior,candidate=(sys.argv[1:3]or ['united24','express25'])
    a=summary(prior);b=summary(candidate)
    rows=[compare(a[k],b[k])for k in sorted(a.keys()&b.keys())]
    print('paired',len(rows))
    for d in rows:print(d['j'],d['partner'],d['role'],d['first'],d['second'])
    stamp={file.name:hashlib.sha256(file.read_bytes()).hexdigest()for file in [D/f'{candidate}.py',D/'lazy25.py']}
    (D/f'profilepairs-{prior}-{candidate}.json').write_text(json.dumps(dict(hashes=stamp,pairs=rows),indent=1),encoding='utf8')
if __name__=='__main__':main()
