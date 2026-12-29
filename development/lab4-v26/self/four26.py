from widepub26 import *
def direct(k,s,c,h):
    y=s//4//k.w
    if y==1:return h&8,h&6
    if y==3:return h&6,h&8
    return (h&6,h&8) if c%k.w==2 else (h,h&8)
def trials():
    for layout in ['32o,42o,22p,52s','32o,42o,22op,52s','32o,42o,22p,52os','32o,42o,22op,52os','32op,42os,22p,52s','32op,42os,22op,52os','32op,42os','32o,42o,22p','32o,42o,52s']:
        for gap,lag in [(4,10),(2,10),(3,0)]:yield layout,gap,lag
def run():
    dst=WORK/'four26.json'
    data=json.loads(dst.read_text())if dst.is_file()else {}
    for i,(layout,gap,lag)in enumerate(trials()):
        key=f'{layout}_{gap}_{lag}'
        if key in data:continue
        power(4200)
        q=query(4,layout,f'c4_{i}',17,mode='known',lag=lag,gap=gap,cap=1400000,food=3,dish=2,early=23,limit=3,filter=direct)
        data[key]=q;dst.write_text(json.dumps(data))
        print(key,q.get('states',0)//1000,q.get('min'),q.get('error',''),flush=True)
if __name__=='__main__':run()

