from cover29 import *
import spot29
agent,_,src=spot29.init('gale+passTest29+3200+4')
import handover29 as hd
enabled=hd.allow
def test(w,a,k,z,i,t,root,mode):
    if i==0:print(t,w.bad,w.last,a.reader.vote(k,z,i,t,8,hd.bank(root/'fit25_arrival10.npz')),enabled(w,a,k,z,i,t,root,mode))
    return enabled(w,a,k,z,i,t,root,mode)
hd.allow=test
bench25.file=locator
spec=read(WORK/'studies/chalk/gale/8-balanced.json')
result,h=bench25.run_one(agent,bench25.Local,8,'balanced',1,spec['cfg']['seed'],True)
orig=np.load(WORK/'studies/chalk/gale/8-balanced.npz')['tr']
a=np.nonzero(h[0,0,:,6]!=orig[0,0,:,6])[0]
print(result['orders'],a[:6])
if len(a):
    b=a[0]
    print('current',h[0,0,max(0,b-3):b+2,:8])
    print('base',orig[0,0,max(0,b-3):b+2,:8])
print([(m.__name__,m.__file__) for m in sys.modules.copy().values() if any(i in m.__name__ for i in ('quay','handover','pantry','courier','arrival','track25','bay26'))])

