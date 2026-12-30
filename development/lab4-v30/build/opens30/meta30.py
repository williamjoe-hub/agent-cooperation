import os,sys,ast,json,collections,itertools,subprocess,time,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ['TEMP']=os.environ['TMP']=str(HERE)
TOP=HERE.parents[2]
SRC=TOP/'lab4-v30/variants/dory/src'
OLD=TOP/'lab4-v29/build/openings'
PUBLIC=json.loads((TOP/'lab4-v27/public-maps.json').read_text(encoding='utf8'))
sys.path.insert(0,str(SRC))
import numpy as np
from dynamics import step, initial
from core import kitchen
from coord import connect,load_library,route,distance
import routes10
code=ast.parse((TOP/'lab4-v26/self/geometry25.py').read_text(encoding='utf8'))
code.body=[a for a in code.body if isinstance(a,ast.FunctionDef)and a.name in ('write_problem','shelves','move_book')]
exec(compile(code,'geometry25.py','exec'))

def spec(m):
    data=initial(PUBLIC[m],0)
    return kitchen(data),tuple(map(tuple,data['objects']))

def problems(m,geo,goal,skip=False):
    k,board=spec(m); layout=shelves(geo)
    p,t,s,ix,*_=move_book(k,layout); data={}
    for u,v in itertools.permutations(sorted(k.moves),2):
        if u//4==v//4:continue
        if m<5 and [u//4,v//4] != [y*k.w+x for x,y in PUBLIC[m]['starts']]:continue
        if m==8 and not (u//4%k.w<4 and v//4%k.w>4):continue
        data.setdefault((ix[u],ix[v]),[]).append((u,v))
    return k,layout,data

def runprint(m,line,tag,verbose=False):
    k,layout,data=problems(m,tag,0)
    ix,score,goal,due,rev,cmd,*_=line.split()
    x,y=list(data.values())[int(ix)][0]; z=(x,y,1,1,(23,)*len(k.pots),())
    when=[]; count=[collections.Counter(),collections.Counter()];sites=[[],[]];runs=[0,0]
    print(f'm{m} {tag} starts={x,y} due={due} {rev}')
    for t,c in enumerate(cmd,1):
        actions=divmod(ord(c)-48,6)
        after,meal=step(k,z,*actions)
        if meal:when.append(t)
        details=[]
        for j,b in enumerate(actions):
            if b==5:
                a=z[j];w=k.w;f=(a//4+(-w,w,1,-1)[a%4]);loc=PUBLIC[m]['grid'][f//w][f%w]
                if loc in 'WP':loc+=f'{f%w}{f//w}'
                move=loc+'- '+ {1:'.',3:'o',5:'p',9:'s'}[after[j+2]]
                count[j][move]+=1;details.append(str(t)+' '+move+'('+str(a//4%w)+str(a//4//w)+')')
                sites[j].append(str(t)+loc+{1:'.',3:'o',5:'p',9:'s'}[after[j+2]])
                runs[j]+=1
            else:details.append('')
        z=after
        if any(details) and verbose: print('%15s %15s %s'%(details[0],details[1],z[4]))
    print('orders',when,'interaction count',runs)
    for site in sites:print(' '.join(site))
    assert len(when)==int(goal) and when[-1]==int(due)
def compare():
    for m in [5,6,7,9]:
        k,board=spec(m);pool=load_library(SRC/'shortcuts24.npz').get(board,());extra=load_library(SRC/'anchors29.npz').get(board,())
        print('m',m,'floor',len(k.floor),'prior',collections.Counter((len(d),d[-1])for t,d,q in pool).most_common(8),'extra',collections.Counter((len(d),d[-1])for t,d,q in extra))
        hs=[]
        for a in OLD.glob(f'full{m}*.json'):
            b=json.loads(a.read_text())
            hs.append((b['min'],-b['success'],b['geo'],b['lag'],b['gap'],a.stem))
        if hs:
            print('hist',collections.Counter(h[:2]for h in hs).most_common(8),'best',sorted(hs)[:2])
if __name__=='__main__':
    if len(sys.argv)<2:compare()
    else:
        s=Path(sys.argv[1]);m=int(sys.argv[2]);g=sys.argv[3]
        lines=s.read_text('ascii').splitlines()
        best=min([q for q in lines if len(q.split())>=6],key=lambda x:int(x.split()[3]))
        runprint(m,best,g,len(sys.argv)>4)

