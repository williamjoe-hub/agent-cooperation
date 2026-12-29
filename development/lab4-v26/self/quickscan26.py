from compact26 import *
from lean26 import *
def run(lo,hi,mode='dual'):
    processed={}
    label='mix'+str(lo)+mode
    dst=WORK/(label+'.json')
    if dst.exists():processed=json.loads(dst.read_text())
    old={}
    for p in ('exch','exch2','dual0lean'):
        for row in json.loads((WORK/(p+'.json')).read_text()).values():
            if 'delta' in row:old[(row['j'],row['geom'])]=row
    for j in range(lo,hi):
        if j%5==4:continue
        power()
        k,row,spec,a=family(j)
        for entries,name in fresh(k).items():
            key=f'{j}_{name}'
            if key in processed:continue
            ref=old.get((j,pretty(k,entries)))
            if mode=='dual'and ref:r={**ref,'method':name}
            else:r=query(j,name,entries,k,row,a,MODES[mode],650000,(0,20,36,44,50,55,62,70))
            processed[key]=r
        dst.write_text(json.dumps(processed))
        print('done',j,flush=True)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))

