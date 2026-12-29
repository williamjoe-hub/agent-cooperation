from pathlib import Path
D=Path('release')
p=Path('replay.py').read_text()
r=p[p.index('def env('):p.index('def packed(')]
r=r[:r.index('def readtrail(')]+r[r.index('def makeplan('):]
p=Path('bundle.py').read_text()
r+='\n'+p[p.index('def entry_key('):p.index('def build(')]
r=r.replace('readtrail(spec)','extract(spec)')
r+=r'''
def build(traces,destination):
    rows=m7_entries(traces[name]for name in SCHEDULES[:-2])
    keep=minimize(rows)
    right=[makeplan(9,extract(traces[p]))for p in SCHEDULES[-2:]]
    export(destination,{7:keep,9:right})

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--search',action='store_true',help='Run the full C++ search')
    parser.add_argument('--work',type=Path,default=D/'jobs')
    parser.add_argument('--output',type=Path,default=D/'rebuilt24.npz')
    args=parser.parse_args()
    traces=run_search(args.work.resolve())if args.search else dict(row.split(' ',1)for row in (D/'events24.txt').read_text().splitlines())
    build(traces,args.output)
    ref=D/'shortcuts24.npz'
    if ref.exists():
        assert coord.load_library(ref)==coord.load_library(args.output)
        print('Verified all entries against the deployed library.')
'''
with (D/'train24.py').open('a',encoding='utf8')as f:f.write('\n'+r)
p=Path('checkbundle.py').read_text().replace('from bundle import *','from train24 import *').replace("verify('shortcuts24.npz',","verify(D/'shortcuts24.npz',")
(D/'verify24.py').write_text(p)

