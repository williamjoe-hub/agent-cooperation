"""Local equivalence and cache-safety checks for the frozen controller."""
from assay import *
from registration import prepare
import ast
sys.path[:0]=[str(D/'supper'/'agent'),str(R/'candidates'/'delta'/'src')]
from core import kitchen
from dynamics import initial,step,encode
import tureen24 as ready
import lane24,brigade24

def tables():
    original=lane24.load(D/'potluck.npz')
    compressed=ready.book()
    assert original.keys()==compressed.keys()
    n=byte=checks=0
    rng=np.random.default_rng(214343)
    for label,(states,actions)in original.items():
        prefix,index,packed=compressed[label]
        recovered=(np.repeat(prefix,np.diff(index).astype(np.int64))<<29)|(packed>>3)
        assert (packed&7<6).all()
        assert np.array_equal(recovered,states)
        assert np.array_equal((packed&7),actions)
        for j in rng.choice(len(states),8192):
            for key in (int(states[j]),int(states[j])+1):
                a=ready.lookup(compressed[label],key)
                b=lane24.lookup(original[label],key)
                assert a==b,(label,key,a,b)
                checks+=1
        n+=len(states)
        byte+=sum(x.nbytes for x in compressed[label])
    print('verified exact state-action roundtrip',n,'bytes',byte,'lookups',checks)

def traces():
    count=0
    for name in WARM:
        for i in range(2):
            tr=read(D/'gallery'/(name+f'-supper.t{i}.json'))
            ref=read(D/'gallery'/(name+f'-booth-raw-502.t{i}.json'))
            for x,y in zip(tr,ref):
                assert all(a[:9]==b[:9]for a,b in zip(x,y)),(name,i)
                count+=len(x)
    print('same actions, states and rewards as development route',count)

def lint():
    a=ast.parse(Path(ready.__file__).read_text())
    names=set()
    for node in ast.walk(a):
        if isinstance(node,ast.Import):names.update(n.name for n in node.names)
        if isinstance(node,ast.ImportFrom):names.add(node.module)
        if isinstance(node,ast.Call)and isinstance(node.func,ast.Name):
            assert node.func.id not in ('eval','open','exec','__import__')
    assert names<=set(('collections','functools','pathlib','numpy','flight24','lane24','brigade24','robust'))
    print('imports',sorted(names))

def pure():
    cm=public()[9];k=kitchen(initial(cm,1))
    base=encode(k,initial(cm,77))
    costs=[]
    for rep in range(2):
        graph=ready.duration(k,43,1,23,23,0,5,-1,False)
        assert graph==348
        actor=ready.Guard()
        z=base
        own=[];last=4
        for t in range(400):
            actor.watch(k,z,0,last)
            u=actor.plan(k,z,0,400-t)
            if u is None:u=4
            assert 0<=u<6
            z,n=step(k,z,u,(1,0,5,4,3,2)[t%6])
            own.append((u,z,n));last=u
        costs.append(own)
    assert costs[0]==costs[1]
    print('two fresh sessions, same 400 states, fixed cost 5 orders',graph)
if __name__=='__main__':
    prepare()
    lint();tables();traces();pure()
