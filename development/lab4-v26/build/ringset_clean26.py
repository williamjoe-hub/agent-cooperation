from lab25 import *
import subprocess
from landmates26 import world
for j in range(64,96):
    if world(j)%5==1 and j%4 not in (1,3):
        subprocess.run([sys.executable,'-B','-E',str(D/'landroll26.py'),'pilgrim','test-breakwater26+1+clean','--n','3','--guard','4900','--mod','32','--offset',str(j-64)],check=True)

