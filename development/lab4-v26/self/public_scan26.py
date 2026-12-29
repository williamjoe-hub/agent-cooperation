"""Enumerate individual shelf exchanges around the public reference schedules."""
from widepub26 import *
def run(m,base,mode,probes):
    k,_=public(m)
    tag='shelf'+str(m)+'_'+base
    dst=WORK/(tag+'.json')
    cases=json.loads(dst.read_text())if dst.exists()else {}
    if probes=='all':
        probes=['-']
        for c in k.counters:
            pos=f'{c%k.w}{c//k.w}'
            if pos in base:continue
            for h in 'osp':probes.append(pos+h)
    for index,extra in enumerate(probes):
        power()
        geo=base+(','+extra if extra!='-'else '')
        if geo in cases:continue
        opts=dict(mode=mode,lag=0,gap=20,cap=2800000,food=3,dish=2,early=23,limit=3)
        name=f'{tag}_{index}'
        result=query(m,geo,name,{5:13,6:17,7:15}[m],**opts)
        cases[geo]=result
        dst.write_text(json.dumps(cases))
        print(m,geo,result.get('states',0)//1000,'best',result.get('min'),result.get('wins'),result.get('total'),result.get('error',''),flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        m,base=arg.split('_')
        run(int(m),base,'skill','all')

