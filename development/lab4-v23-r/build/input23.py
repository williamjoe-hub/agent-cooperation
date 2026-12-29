"""Prepare the discrete simulator board, development partner ensemble and C++ compiler."""
from lab23 import *
from core import kitchen
from dynamics import initial
from concurrent.futures import ThreadPoolExecutor
import subprocess,argparse
poolnames=['team','coop','clerk','moss','rose','birch','lilac','weave']
def makeboard(m):
    k=kitchen(initial(m,1))
    t=[str(k.w),str(len(m['grid'])),*(''.join(r).replace(' ','.')for r in m['grid']),str(int(k.ring))]
    pairs=[]
    for i in range(96):
        o=initial(m,107930+i)
        a,b=[(p['position'][1]*k.w+p['position'][0])*4+p['direction'] for p in o['players']]
        pairs.extend(((a,b),(b,a)))
    t+=[str(len(pairs)),*(f'{a} {b}'for a,b in pairs)]
    t.append(' '.join(str(k.pot_cost[g]) for g in k.pots))
    for s in sorted(k.moves):
        t.append(' '.join(str(k.first.get(x,{}).get(s,-1))for x in range(k.w*len(m['grid']))))
    return '\n'.join(t)
def makepool():
    out=[str(len(poolnames))]
    for p in poolnames:
        partner=peer(p)
        a=partner.cfg
        assert a['nav']=='pose'
        out.append(' '.join(map(str,[*a['width'],a['temperature'],a['noise']])))
        for matrix in partner.w:out.append(' '.join(map(str,np.ravel(matrix).tolist())))
    return '\n'.join(out)
def compile_policy(name='league18'):
    target=D/(name+('.exe'if os.name=='nt'else ''))
    subprocess.run(['g++','-static','-std=c++17','-O3','-march=haswell','-fno-strict-aliasing','-ffast-math','-I'+str(V/'src'),str(D/(name+'.cpp')),'-o',str(target)],check=True)
    return target
def prepare(m,bank):
    ms=[public()[int(m)]] if m.isdigit()else [generate(m,s)for s in range(6981250,6981442)]
    return ('\n'.join([str(len(ms))]+[makeboard(z)for z in ms]+[bank])+'\n').encode()

