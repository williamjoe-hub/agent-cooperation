from meta30 import *
from collections import defaultdict,deque
from scipy.optimize import linprog,OptimizeWarning
from scipy.sparse import coo_matrix
from warnings import filterwarnings
filterwarnings('ignore', category=OptimizeWarning)
s=(TOP/'lab4-v26/self/bound26.py').read_text(encoding='utf8')
s=s[s.index('def solve'):s.index("if __name__")]
s=s.replace('def solve(k,','def solve(k,prop=None,').replace('if verbose:', 'if verbose:').replace("equal=[","if prop is not None:\n        for e,(x,a,y,b,c,sym,d,stock)in enumerate(E):\n            if sym=='bP':eq(e,('ratio',),1.*(k.pots[0]==c)-prop)\n    equal=[")
exec(s)
for arg in sys.argv[1:]:
    m=int(arg);k,board=spec(m)
    print('m',m,'pots',k.pots)
    solve(k,verbose=1)
    g={5:13,6:17,7:15,9:14}[m]
    for n in range(g+1):
        val,E,red,dual=solve(k,n/g)
        print(n,round(val*g,2),end=' | ')
    print()
