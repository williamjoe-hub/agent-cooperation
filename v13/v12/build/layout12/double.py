from inspect12 import *
import subprocess
def run(idx,goal,lim,dir):
 m=maps[idx]['grid']
 data=f'{len(m[0])} {len(m)}\n'+ '\n'.join(x.replace(' ','.')for x in m)+f'\n{idx} {goal} {lim} {dir}\n'
 with open(D/f'out{idx}-{dir}.dat','w')as out,open(D/f'run{idx}-{dir}.log','w')as err:
    r=subprocess.run([str(D/'double.exe')],input=data,text=True,stdout=out,stderr=err)
    return r.returncode
if __name__=='__main__':
 print(run(*map(int,sys.argv[1:])))

