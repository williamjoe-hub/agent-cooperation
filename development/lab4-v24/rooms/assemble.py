"""Select one tested route and produce the two local release files."""
from pathlib import Path
import os,sys,hashlib,subprocess
D=Path(__file__).resolve().parent
def assemble(option):
    family=option//100
    variant=option%100
    assert family in (0,1,2,4,5,7)and variant in (2,7,12)
    activation=(16,10,13,20,16,16,16,12)[family]
    core=(D/'roundabout.py').read_text()
    core=core.replace('from collections import Counter','from pathlib import Path\nfrom collections import Counter')
    core=core.replace('from robust import journeys','from robust import journeys\nimport numpy as np\nimport flight24\nimport lane24')
    core=core.replace('        self.loads = 0\n','').replace('        self.age = 0\n','')
    core=core.replace('        self.age += 1\n','')
    core=core.replace('        if old[j+2] == 3 and g != 3 and face(r) in k.pots:\n            self.loads += 1\n','')
    core=core.replace('        self.variant = mode%20\n        mode = (24, 48, 32, 8)[mode//20%4]\n','')
    core=core.replace(', mode):','):').replace(',mode)',')')
    core=core.replace('                if mode in (8,32) and min(pots) <= 20 and cell != 61:\n                    value += 5\n','')
    core=core.replace('if mode in (24,32) and pots[0] > 21:', 'if pots[0] > 21:')
    core=core.replace('        v = self.variant\n','')
    head=core.index('        minimum =')
    foot=core.index('            if tours:', head)
    routes=['(189, 82, 113, 124, 60)','(113, 82, 189, 124, 60)','(82, 124, 113, 189, 60)']
    code='''        # After an extended wait, free the approach to a station. Each
        # waypoint includes facing and translation. Abandon a retreat as
        # soon as the other cook moves or if the route becomes blocked.
        if self.reader.hand >= 27 and self.reader.still >= 4 and not self.pulse:
            tours = ()
            if cell == 61 and q == 52:
                tours = '''+routes[variant//5]+'''
            if cell == 9 and q == 10:
                tours = (82, 127, 201, 189)
'''
    if variant<10:
        code+='''            if (cell == 17 and q == 16) or (cell == 6 and q == 15):
                tours = (160, 124, 52, 209, 113)
'''
    core=core[:head]+code+core[foot:]
    core=core.replace('if v%5 and jam == 1','if jam == 1')
    core=core.replace('for x,vv in z[5] if x in WALL and vv == 3','for x,value in z[5] if x in WALL and value == 3')
    core=core.replace('s, b, h, g = z[i], z[1-i], z[i+2], z[3-i]', 's, b, h = z[i], z[1-i], z[i+2]')
    body=(D/'route_text.py').read_text().split('\n',1)[1]
    body=body.replace('e.track24.t >= 16 and strength',f'e.track24.t >= {activation} and strength')
    if family in(4,5,7):
        core=core.replace('        self.reader = Run()','        self.reader = Run()\n        self.trust = 0')
        body=body.replace('    if active and not gate:', '''    plan.trust = 26 if active else max(0,plan.trust-1)
    if plan.trust and not scratch:
        active = True
    if active and not gate:''')
    if family in(5,7):
        body=body.replace('e.track24.t < 8', 'e.track24.t < 16')
    code=core+'\n\n'+body
    assert 'mode in' not in code and 'variant'not in code and 'self.loads'not in code
    compile(code,'tureen24.py','exec')
    target=D/'supper'/'agent'
    target.mkdir(parents=True,exist_ok=True)
    path=target/'tureen24.py'
    path.write_text(code,encoding='utf8',newline='\n')
    env=dict(os.environ,RAYON_NUM_THREADS='1',RUFF_CACHE_DIR=str(D/'tmp'/'ruff'))
    subprocess.run(['ruff','format','--no-cache',str(path)],cwd=D,env=env,check=True)
    subprocess.run(['ruff','check','--no-cache','--select','F',str(path)],cwd=D,env=env,check=True)
    data=target/'banquet24.npz'
    data.write_bytes((D/data.name).read_bytes())
    for f in (path,data):print(f.name,hashlib.sha256(f.read_bytes()).hexdigest(),f.stat().st_size)
if __name__=='__main__':assemble(int(sys.argv[1]))
