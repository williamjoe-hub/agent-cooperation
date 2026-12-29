"""Assemble only inference code from the selected development candidates."""
from pathlib import Path
import ast,os,re,sys,subprocess,hashlib,json
D=Path(__file__).resolve().parent
OUT=D/sys.argv[1]
OUT.mkdir(exist_ok=True)
os.environ['BLACK_CACHE_DIR']=str(D/'fmt')
os.environ['RUFF_CACHE_DIR']=str(D/'lint')
os.environ['TEMP']=os.environ['TMP']=str(D)
def block(name,left,right=None):
    x=(D/f'{name}.py').read_text(encoding='utf8')
    a=x.index(left)
    b=x.index(right,a+len(left))if right else None
    return x[a:b].strip()+'\n'
os.environ['RAYON_NUM_THREADS']='1'
files={}
def save(name,x):
    ast.parse(x)
    target=OUT/f'{name}.py'
    target.write_text(x,encoding='utf8')
    subprocess.run(['ruff','format','--no-cache','--line-length','100',str(target)],check=True)
    subprocess.run(['ruff','check','--no-cache','--select','F821,F401,F841,F811','--fix','--unsafe-fixes',str(target)],check=True)
    files[target.name]=hashlib.sha256(target.read_bytes()).hexdigest()

work='''"""Team service forecasts and a finite-horizon graph of reachable interaction poses.

At each decision, score the first task under several forecasts of teammate pace
and plate timing. Planner memoization contains deterministic state transitions,
not episode histories. Geometry keys are immutable kitchens.
"""

from functools import lru_cache
from operator import itemgetter
from dynamics import advance17,step
from weather25 import Log
from freight24 import layout,path
from district25 import speed

'''
m=block('concert26','@lru_cache')
m=re.sub(r'^        self\.(failures|loss|wait|conflicts)=.*\n','',m,flags=re.M)
m=m.replace('def beliefs(self,k,z,i,diverse):','def beliefs(self):').replace('        if not diverse:return ((main,1.),)\n','')
m=m.replace('class Member(Log):','class Member(Log):\n    """Infer pace and loading preferences from only this episode."""')
work+=m+'\n'
g=block('concerto26','def sites','def choose(')
g=re.sub(r'CONFIG=.*?\n@lru_cache\(4096\)','@lru_cache(4096)',g,flags=re.S)
g=g.replace('def value(k,z,mode):\n    if not mode:return stock_value(k,z)','def value(k,z):\n    """Potential of ingredients, current orders and carried inventory."""')
g=g.replace('value(k,z,func)','value(k,z)').replace('value(k,y,func)','value(k,y)').replace('value(k,root,func)','value(k,root)')
g=g.replace('def evaluate(k,root,belief,horizon,config):','def evaluate(k,root,belief,horizon):\n    """Bounded beam expansion with a separate root choice for each station."""')
g=g.replace('span,width,tick,func,multi=CONFIG[config]','span,width,tick=36,3,5')
g=g.replace('span,width,tick,func,multi=CONFIG[mode]','span=36')
g=g.replace('evaluate(k,root,belief,min(h,span+1),mode)','evaluate(k,root,belief,min(h,span+1))')
g=g.replace('r.beliefs(k,z,i,multi)','r.beliefs()')
g=g.replace('plan(k,z,i,r,h,mode)','plan(k,z,i,r,h)')
g=g.replace('attempt(k,z,i,r,h,mode)','attempt(k,z,i,r,h)')
g=g.replace('def observed(k,z,i,r,h):','def observed(k,z,i,r,h):\n    """Reuse the chosen route while the poses and job type still agree."""')
g=g.replace('k,z,i,r,h):\n    if r.retreat:', 'k,z,i,r,h):\n    """Commit to one interaction, then reconsider with fresh evidence."""\n    if r.retreat:')
g=g.replace('def exits(k,z,belief):','def exits(k,z,belief):\n    """Bit sets track the free cells reachable after each predicted move."""')
save('service_graph26',work+g)

guard='''"""Recovery for blocked stations and single-file terminal aisles."""
from functools import lru_cache
from heapq import heappop, heappush
from dynamics import step
from robust import journeys
from aisle25 import lanes
from work13 import area
from spring25 import eligible

'''
p=block('pressure26','@lru_cache','def choose')
p=p.replace('def pressure(k,z,i,r,mode):','def pressure(k,z,i,r):')
p=re.sub(r'        if dy<0:.*?        if dx>dy:', '        if dy<0:continue\n        if dx>dy:',p,flags=re.S)
p=re.sub(r'^            if mode==1 .*\n','',p,flags=re.M)
p=p.replace('def pockets(k):','def pockets(k):\n    """Chains with a single entrance and a usable station along their walls."""')
guard+=p
a=block('usher26','def inner','def choose')
a=a.replace('def inner(k,z,i,r,strong):','def inner(k,z,i,r):\n    """Do an interior job or keep moving toward the only exit."""')
a=re.sub(r'        if dx<=dy:.*?        if not strong and r.last_hand<4','        if dx<=dy:continue\n        if r.last_hand<4',a,flags=re.S)
a=a.replace('if strong or r.dry>=13:','if r.dry>=13:')
guard+=a
b=block('tempest26','@lru_cache','def collaborate')
b=b.replace('def prior(e,o):return e.prior25(o)\n','')
b=b.replace('pressure(k,z,i,r,0)','pressure(k,z,i,r)')
b=b.replace('def opening(k,z,i,r,h,solver):','def opening(k,z,i,r,h,solver):\n    """Reserve the near side of a narrow passage before the first deadlock."""')
guard+=b
c=block('recovery26','@lru_cache','MODE=0')
c=c.replace('def detour(k,s,h,ts,it,y):','def detour(k,s,h,ts,it,y,extended):')
c=c.replace('Best event sequence to one delivery, avoiding the other cook.','Bounded event search for a delivery while avoiding the occupied cell.')
c=c.replace('    budget=225','    budget=225 if extended else 160')
c=c.replace('            candidate=seq+routes[goal][0][1]','            candidate=seq+routes[goal][0][1]\n            if not extended:return candidate')
c=c.replace('def escape(k,z,i,r,horizon,mode):','def escape(k,z,i,r,horizon,extended=True):\n    """Switch to the reachable work area when the partner remains stuck."""')
c=c.replace('        r.solo_deadline=0\n','')
full=block('recovery26','    if not (r.still>=16','    r.solo_plans+=1').strip()
quick=block('freeze26','    if not(r.still>=12','    r.solo_plans+=1').strip()
c=c.replace('    '+full,'    if extended:\n        '+full+'\n    else:\n        '+quick)
c=c.replace('detour(k,s,h,ts,it,q//4)','detour(k,s,h,ts,it,q//4,extended)').replace('if not seq and mode and','if not seq and extended and')
save('aisle_guard26',guard+c)

ctrl='''"""Override only connected, unseen kitchens after the self-coordination prefix ends."""
from dynamics import encode
from work13 import area
from clock25 import plan
from district25 import speed
from service_graph26 import Member,attempt
from aisle_guard26 import escape,critical,inner,opening

def prior(e,o):
    return e.prior25(o)

'''
a=block('buoy26','class Watch')
a=re.sub(r'^        self\.(episode|delivered|progress|suspect)=.*\n','',a,flags=re.M)
a=a.replace('                    self.delivered+=1\n','')
a=a.replace('def antidote(k,z,i,r,h,mode):\n    mild=mode in (1,3)\n    early=mode in (2,3)','def intervene(k,z,i,r,h):\n    """Let normal service continue until an actual stall or delivery gap appears."""')
a=re.sub(r'    if early and .*?\n        r.intervene=True\n','',a)
a=a.replace('if mode!=4 and r.t>=62','if r.t>=62')
a=re.sub(r'    if mild and .*?    a=escape','    a=escape',a,flags=re.S)
a=a.replace('antidote(k,z,i,r,h,MODE)','intervene(k,z,i,r,h)')
a=a.replace('attempt(k,z,i,r,h,0)','attempt(k,z,i,r,h)')
a=a.replace('old_escape(k,z,i,r,h,0)','escape(k,z,i,r,h,False)').replace('escape(k,z,i,r,h,1)','escape(k,z,i,r,h)')
a=a.replace('inner(k,z,i,r,False)','inner(k,z,i,r)')
a=a.replace('    k=e.k;where=area(k)','    if e.surface24 is not None or not e.response.unseen or e.active or e.k.bridge:return old(e,o)\n    k=e.k;where=area(k)')
a=a.replace('buoy26','connected26')
if 'noopen' in sys.argv:
    a=a.replace('if where<0:return old(e,o)','if where<=0:return old(e,o)')
    a=re.sub(r'        elif where==0:.*?        elif where in','        elif where in',a,flags=re.S)
a=a.replace("    k=e.k;where=area(k)","    k=e.k\n    if len(k.onions)!=1 or len(k.plates)!=1 or len(k.goals)!=1:return old(e,o)\n    where=area(k)")
a=a.replace("def choose(e,o,old,solver=plan):", "def choose(e,o,old,solver=plan):\n    \"\"\"Retain the supplied existing policy when no special action is needed.\"\"\"")
save('connected26',ctrl+a)
( D/(OUT.name+'-files.json')).write_text(json.dumps(files,indent=1),encoding='utf8')
print(files,flush=True)





