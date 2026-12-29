"""Build the second frozen controller with a narrower service recovery gate."""
from pathlib import Path
import ast,sys,json,hashlib,subprocess,os
D=Path(__file__).resolve().parent
OUT=D/sys.argv[1]
OUT.mkdir(exist_ok=True)
os.environ['RAYON_NUM_THREADS']='1'
os.environ['RUFF_CACHE_DIR']=str(D/'lint')
os.environ['TEMP']=os.environ['TMP']=str(D)

src=D/'round1' if (D/'round1').exists() else D/'release'
for name in ('aisle_guard26.py','service_graph26.py'):
    (OUT/name).write_bytes((src/name).read_bytes())

source=(src/'connected26.py').read_text(encoding='utf8')
head=source[:source.index('class Watch')]
choose=source[source.index('def choose'):]
watch='''class Watch(Member):
    """Count correlated failures between successful deliveries."""
    def __init__(self):
        super().__init__()
        self.silent=0
        self.intervene=False
        self.last_meal=0
        self.backlog=0
        self.jammed=0
        self.emergency=0

    def update(self,k,z,i):
        old=self.prev
        self.learn(k,z,i)
        if old is None:return
        for who in (0,1):
            if old[who+2]==9 and z[who+2]==1:
                s=old[who]
                if s//4+(-k.w,k.w,1,-1)[s%4] in k.goals:
                    self.last_meal=self.t
                    self.emergency=0
                    self.jammed=0
        self.silent=self.t-self.last_meal
        self.backlog=self.backlog+1 if min(z[4])==0 else 0
        self.jammed+=int(self.clash>=1 or self.still>=6 or self.count>=4)
        # Separate stalled traffic from time spent waiting for a burner.
        dry=self.dry
        no_motion=self.still>=16 and self.peer_hand>=19
        frozen=dry>=25 and min(self.last_hand,self.peer_hand)>=14
        severe=dry>=33 or dry>=20 and self.count>=6 or no_motion and dry>=18
        stale=self.silent>=max(75,2.7*speed(k)) and (self.jammed>=12 or self.backlog>=34)
        if severe or frozen or stale:
            self.emergency+=1

def intervene(k,z,i,r,h):
    """Recover through one delivery before giving the normal service policy another turn."""
    if r.emergency>=2:
        r.intervene=True
    if not r.intervene:return
    if not r.emergency and r.silent<3:
        r.intervene=False
        r.queue.clear()
        return
    a=escape(k,z,i,r,h)
    if a is not None:
        r.queue.clear()
        return a
    return attempt(k,z,i,r,h)


'''
if 'earlier'in sys.argv:
    watch=watch.replace('if r.emergency>=2:', 'if r.emergency>=2 or r.backlog>=25 and r.dry>=17 or r.silent>=max(63,2.45*speed(k)) and r.jammed>=8:')
if 'critical_front'in sys.argv:
    watch=watch.replace('self.emergency=0\n\n    def update', 'self.emergency=0\n        self.risk=0\n\n    def update')
    watch=watch.replace('        self.jammed+=', '''        jam=self.last_hand>=10 and self.peer_hand>=10 and (self.dry>=15 or self.count>=3 or self.clash>=3)
        covered=self.still>=14 and self.peer_hand>=17
        self.risk=self.risk+1 if jam or covered else max(0,self.risk-1)
        self.jammed+=''')
    watch=watch.replace('def intervene(k,z,i,r,h):', 'def intervene(k,z,i,r,h,terminal):')
    watch=watch.replace('    if r.emergency>=2', '''    # Exclusive terminal stations cannot be reached along a second route.
    # Give their queues a shorter grace period and maintain the recovery policy.
    if terminal:
        if r.risk>=2 or r.dry>=22 or r.backlog>=27 and r.dry>=10:
            r.intervene=True
        if r.t>=62 and r.silent>=max(56,speed(k)*2.2):
            r.intervene=True
    elif r.emergency>=2''')
    watch=watch.replace('if not r.emergency and r.silent<3:', 'if not terminal and not r.emergency and r.silent<3:')
    choose=choose.replace('a = intervene(k, z, i, r, h)','a = intervene(k, z, i, r, h, active)')
choose=choose.replace('r.dry >= 11 or r.clash >= 2 or r.count >= 3', '(r.dry >= 23 or r.clash >= 4 or r.count >= 5) and (r.dry >= 14 or r.still >= 12)')
if 'keep_rule'in sys.argv:
    choose=choose.replace('if (r.dry >= 23','if (active or r.available()) and (r.dry >= 23')
if 'critical_front'in sys.argv:
    choose=choose.replace('if (active or r.available()) and (r.dry >= 23','if (active and (r.dry>=11 or r.clash>=2 or r.count>=3)) or r.available() and (r.dry >= 23')
if 'no_bottleneck'in sys.argv:
    choose=choose.replace('if where <= 0:', 'if where not in (1,3):')
    choose=choose.replace('elif where in (2, 3):','elif where==3:')
target=OUT/'connected26.py'
target.write_text(head+watch+choose,encoding='utf8')
subprocess.run(['ruff','format','--no-cache','--line-length','100',str(target)],check=True)
subprocess.run(['ruff','check','--no-cache','--select','F821,F401,F841,F811',str(OUT)],check=True)
files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in OUT.glob('*.py')}
assert len(files)==3
for p in OUT.glob('*.py'):ast.parse(p.read_text(encoding='utf8'))
(D/(OUT.name+'-files.json')).write_text(json.dumps(files,indent=1),encoding='utf8')
print(files,flush=True)



