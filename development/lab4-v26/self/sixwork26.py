"""Try chained temporary shelves adjacent to the service lane on public board 6."""
from target26 import query, WORK, power
import json,sys
def directed(variant):
    def rule(k,s,c,h):
        if c==4*k.w+2:
            if s//4%k.w==1:
                return h,(4 | (8 if variant&1 else 0)) & h
            return ((4 if variant&2 else 0)|(2 if variant&4 else 0)) & h,h
        return h,h
    return rule
def configs(mode):
    if mode==0:
        for base in ['24os,34O,56s','24os,34o,56S','24Os,34o,56s','24oS,34o,56s','24ops,34O,56s','24ops,34o,56S','24os,34Op,56s','24os,34Ops,56s','24os,34O,56S']:
            for variant in (3,):yield base,variant,0,3,1,3
    if mode==1:
        for extra in ['26o','26p','26s','23o','23s','23p','02o','02s','03o','03p','03s','05o','05p','05s','46o','46p','46s','65s','64s','32o','10o']:
            yield f'24os,34o,56s,{extra}',1,0,2,1,3
    if mode==2:
        for x in ['24ops,34ops,56s','24ops,34po,56s','24ops,34op,56S','24os,34op,56s','24os,34os,56s','24Os,34o,56s','24os,34O,56s','24os,34o,56S']:
            for variant in (3,7):yield x,variant,8,3,1,3
    if mode==3:
        for x in ['24ops,34ops,56s','24ops,34O,56S','24os,34O,56s','24os,34o,56S','24os,34O,56s,46s','24os,34Os,56s','24os,34o,56sp','24ops,34o,56s,26s']:
            for variant in (3,):yield x,variant,1,2,2,3
def run(group,cap):
    out=WORK/f'six_{group}.json'
    data=json.loads(out.read_text())if out.is_file()else {}
    for i,(geo,variant,lag,gap,dish,limit)in enumerate(configs(group)):
        key=f'{geo}_{variant}_{lag}_{gap}_{dish}_{limit}'
        if key in data:continue
        power(4100)
        result=query(6,geo,f'six_{group}_{i}',17,mode='skill',lag=lag,gap=gap,cap=cap,food=3,dish=dish,early=21,limit=limit,filter=directed(variant))
        data[key]=result
        out.write_text(json.dumps(data))
        print(geo,variant,result.get('states',0)//1000,result.get('min'),result.get('error',''),flush=True)
if __name__=='__main__':
    for g in sys.argv[2:]:run(int(g),int(sys.argv[1]))

