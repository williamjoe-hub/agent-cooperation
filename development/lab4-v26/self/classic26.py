from widepub26 import *
def focus(k,s,c,mask):
    if c==12:
        q=s//4
        return (mask if q in (11,17)else 0,mask if q in (7,13)else 0)
    return mask,mask
def run(label,cap):
    dst=WORK/f'{label}.json';data=json.loads(dst.read_text())if dst.exists()else {}
    cases=['22op','22ops']
    for c in ['20','42','01','34','43','10']:
        for h in ['o','p','s']:
            cases.append('22op,'+c+h)
    for i,layout in enumerate(cases):
        if layout in data:continue
        power(4050)
        path=f'{label}_{i}'
        r=query(1,layout,path,19,mode='known',lag=4,gap=3,cap=cap,food=3,dish=2,early=23,limit=2,filter=focus)
        data[layout]=r
        dst.write_text(json.dumps(data))
        print(layout,r.get('states',0)//1000,r.get('min'),r.get('error',''),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))

