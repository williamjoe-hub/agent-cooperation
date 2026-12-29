from study25 import *
from stock25 import choices

def groups(k):
    rows=choices(k)
    types={h:[(v,c,h) for v,c,g,*_ in rows if g==h]for h in (1,2,3)}
    allrows=[row[:3]for row in rows]
    def heads(hs):
        need={}
        for char in hs:
            h='.ops'.index(char)
            i=need.get(h,0);need[h]=i+1
            if i<len(types[h]):yield types[h][i]
    def setting(group):
        entries={}
        for _,c,h in group:
            entries[c]=entries.get(c,0)|(1<<h)
        return tuple(sorted(entries.items()))
    configs={}
    def add(name,group,limit):
        key=setting(group),limit
        if key not in configs:configs[key]=name
    add('top',allrows[:2],4)
    for s in ('os','op','oo','ss','oop','oos','ops'):
        add(s,heads(s),4)
    add('top3',allrows[:3],4)
    add('hub',[(0,allrows[0][1],h)for h in (1,2,3)],4)
    add('top1',allrows[:3],1)
    add('top4',allrows[:4],1)
    add('trio',heads('ops'),1)
    add('stock',heads('oops'),1)
    add('tray',heads('opss'),1)
    add('plates',heads('opps'),1)
    add('wide',heads('ooppss'),1)
    if any(sum(x==1 for x in k.dist[c].values())>1 for c in k.counters):
        add('arms',[row[:3]for row in rows if row[3]!=row[4]][:5],1)
    hub=[(0,allrows[0][1],h)for h in (1,2,3)]
    add('pairs',hub+allrows[:3],1)
    add('dual',hub+[(0,allrows[1][1],h)for h in (1,2,3)],1)
    for h in (1,2,3):
        if len(types[h])>=3:
            add('split'+str(h),types[h][1:3],4)
    return configs

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int,default=50)
    parser.add_argument('--cap',type=int,default=530000)
    parser.add_argument('--which',default='')
    parser.add_argument('--tags',default='')
    a=parser.parse_args()
    dst=WORK/(a.name+'.json')
    meta=json.loads(dst.read_text())if dst.exists()else {}
    chosen=list(map(int,a.which.split(',')))if a.which else range(a.start,a.stop)
    known=json.loads((WORK/'selections1.json').read_text())
    existing={(r['j'],r['geom']):r for r in known.values()if 'geom'in r}
    for j in chosen:
        if j%5==4:continue
        power()
        k,row,spec,p,b=development(j)
        for (setting,limit),method in groups(k).items():
            tag=f'{j}_{method}'
            if a.tags and method not in a.tags.split(','):continue
            if tag in meta:continue
            power()
            geom=pretty(k,setting)
            if limit>1 and (j,geom)in existing:
                r=existing[j,geom].copy();r['method']=method
            else:r=test(j,method,setting,k,row,b,(3,2,23,0,limit),a.cap)
            meta[tag]=r
            dst.write_text(json.dumps(meta))
        print('finished',j,'memory',mem(),flush=True)

