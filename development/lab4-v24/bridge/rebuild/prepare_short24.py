"""Public short handoff puzzle plus legal demonstration start states."""
from pathlib import Path
import sys
FOLDER=Path(__file__).resolve().parent
sys.path.insert(0,str(FOLDER.parent))
from bench24 import *
from input22 import makeboard,makepool
def board():
    spec=public()[2]
    k=kitchen(initial(spec,1))
    lines=makeboard(spec).splitlines()
    lines[len(spec['grid'])+2]+=' '+' '.join(str(k.relay[c])for c in k.bridge)
    demos=set()
    for g in ('dev','rules'):
        for job in jobs(g,"2",4):
            x=cached(*job,None,True)
            for r,trace in zip(x['runs'],x['traces']):
                if r['left']:continue
                i=r['role']
                for t,z in enumerate(trace):
                    if any(c not in k.bridge or h==9 for c,h in z[5]):continue
                    if z[i+2]==3 and max(z[4])<=20 or z[i+2]==5 and min(z[4])>20:continue
                    stock=dict(z[5])
                    demos.add((z[i],z[1-i],z[2+i],z[3-i],*z[4],*(stock.get(c,1)for c in k.bridge)))
    lines+=[makepool(),str(len(demos))]+[' '.join(map(str,demo))for demo in sorted(demos)]
    (FOLDER/'short24.in').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('demos',len(demos))
if __name__=='__main__':board()
