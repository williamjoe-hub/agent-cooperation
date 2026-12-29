"""Summarize decision timings from the development records, excluding untouched maps."""
from paired25 import *
import json
def main():
    found=[]
    for p in (U/'data').glob('*-2-united24.dat'):
        j,name,n,model=p.stem.split('-')
        j=int(j)
        if not 0<=j<64:continue
        d=read(p)
        if d.get('cost',0)<=0 or 'pre'not in d:continue
        scores=d['scores']
        first_break=[next((i for i,x in enumerate(tr)if not x[9]),400)for tr in d['traces']]
        role=FAMS[j%4]
        found.append(dict(j=j,peer=name,family=role,seconds=d['cost'],pre=d['pre'],post=d['cost']-d['pre'],peak=d['peak'],scores=scores,mismatches=first_break))
    for kind in ('post','peak','seconds'):
        rows=sorted(found,key=lambda x:-x[kind])
        print(kind,'total',len(found))
        for item in rows[:13]:
            print(item['j'],item['family'],item['peer'],*[round(item[k],3)for k in ('post','pre','peak','seconds')],item['scores'],item['mismatches'])
    (D/'timing-dev.json').write_text(json.dumps(found,indent=1),encoding='utf8')
if __name__=='__main__':main()

