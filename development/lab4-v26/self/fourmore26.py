from widepub26 import *
def doors(k,s,c,h):
    if c//k.w!=2:return h,h
    y=s//4//k.w
    if y==1:return h&8,h&6
    if y==3:return h&6,h&8
    return (h&6,h&8) if c%k.w==2 else (h,h&8)
def variants(kind):
    if kind==0:
        for geo in ('32os,42o,52s','32o,42os,52s','32o,42o,52os','32op,42o,52s','32o,42op,52s','32o,42o,52ps','32o,42o,52s,22o','32o,42o,52s,22s'):
            yield geo
    if kind==1:
        for c in ('10','20','50','60','01','71','03','73','14','24','54','64'):
            for h in 'sop':yield '32o,42o,52s,'+c+h
    if kind==2:
        for geo in ('32os,42os,52s','32op,42os,52s','32os,42op,52s','32op,42o,52os','32o,42os,52os','32o,42o,52s,22op','32os,42o,52s,22o','32o,42os,52s,22o','32o,42o,52os,22o'):
            yield geo
def run(kind,cap):
    dst=WORK/f'door{kind}.json'
    data=json.loads(dst.read_text())if dst.is_file()else {}
    for i,geo in enumerate(variants(kind)):
        if geo in data:continue
        power(4200)
        args=dict(mode='known',lag=3,gap=2,cap=cap,food=3,dish=2,early=23,limit=4,filter=doors)
        q=query(4,geo,f'door{kind}_{i}',17,**args)
        if 'error'in q:
            args.update(lag=0,gap=1,dish=1,early=22)
            q=query(4,geo,f'door{kind}_{i}',17,**args)
        data[geo]=q;dst.write_text(json.dumps(data))
        print(geo,q.get('states',0)//1000,q.get('min'),q.get('error',''),flush=True)
if __name__=='__main__':
    for kind in sys.argv[2:]:run(int(kind),int(sys.argv[1]))

