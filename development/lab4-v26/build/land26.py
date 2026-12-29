"""Read our team's paired procedural test episodes, put all new results under build/land."""
from lab25 import *
import argparse
T=R/'terrain';sys.path[:0]=[str(T)]
import bench
os.environ['TEMP']=os.environ['TMP']=os.environ['TMPDIR']=str(R/'temp')
LAND=D/'land';LAND.mkdir(exist_ok=True)
sys.path[:0]=[str(B),str(D)]
def locate(j,who,n,tag):
    folder=(bench.RAW if tag==bench.CONTROL else LAND)/tag
    if tag!=bench.CONTROL:folder.mkdir(exist_ok=True)
    return folder/f'{j:03d}-{who}-{n}.dat'
bench.samplefile=locate
def iterate(j):
    return [(name,int(name.stem.split('-')[-1]),name.stem.split('-')[1])for name in sorted((bench.RAW/'v25').glob(f'{j:03d}-*.dat'))if name.stem.split('-')[1]in bench.STYLES]
def work(tag,js):
    guard(5300)
    agent=bench.submission.Agent(B)
    stats=[]
    for j in js:
        for src,n,who in iterate(j):
            if available()<4300:guard(5300)
            old=bench.read(src)
            d=bench.run(agent,j,who,n,tag)
            assert old['layout']==d['layout']
            left=sum(old['scores']);right=sum(d['scores'])
            row=[j,who,n*2,left,right,round(d['decision'],3),round(old['decision'],3),round(d['peak'],3)]
            print(tag,bench.family(j),*row,flush=True);stats.append(row)
        bench.purge()
    if stats:
        a=np.asarray([x[2:]for x in stats]);print(tag,'total',a[:,0].sum(),'gain',round((a[:,2]-a[:,1]).sum()/a[:,0].sum(),3),'time',a[:,3:5].sum(0),'peak',a[:,5].max(),flush=True)
def training(j):return j<16 or 40<=j<96
def js_for(family):return [j for j in range(96)if training(j)and bench.family(j)==family]
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tag');ap.add_argument('family')
    ap.add_argument('--offset',type=int,default=0);ap.add_argument('--mod',type=int,default=1);ap.add_argument('--limit',type=int,default=100)
    arg=ap.parse_args()
    js=js_for(arg.family)[arg.offset::arg.mod][:arg.limit]
    work(arg.tag,js)
