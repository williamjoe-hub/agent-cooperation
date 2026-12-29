"""Validate and analyse paired suites. Resample starts jointly within each map."""
from lab25 import *
from tournament25 import archive_path,manifest,draw
from bench25 import RULES
def scores(v):
    rows=v['rows']
    return dict(batch=max(r['max_batch_seconds']for r in rows),cpupeak=max(r['max_cpu']for r in rows),peak=max(r['act_seconds']for r in rows),
            total=sum(r['act_seconds']for r in rows),cpu=sum(r['cpu']for r in rows),init=max(r['init_seconds']for r in rows),
            elapsed=sum(v['seconds']))
def load(tag,suite):
    name=R/'logs'/f'{tag}-{suite}.json'
    if tag=='base'and suite=='harbor' and not name.exists():name=H/'logs/src-harbor.json'
    v=read(name);assert v['archive']==sha(archive_path(tag))
    if tag=='base':assert v['archive']==ANCHOR
    if tag!='base'or suite!='harbor':
        current=manifest(tag,suite)
        assert all(v[k]==w for k,w in current.items())
    check=sum((draw(v,k) for k in range(20)),[])
    assert len(check)==len(v['rows'])==120
    for r,o in zip(v['rows'],check):
        assert all(r[k]==w for k,w in o.items())
        assert len(r['orders'])==16 and np.mean(r['orders'])==r['mean']
        assert all(isinstance(x,int)and x>=0 for x in r['orders'])
    return v
def compare(tag,suite,base='base',verbose=True):
    a,b=[load(which,suite)for which in (base,tag)]
    for k in 'name ids partners maps training seed actors source'.split():assert a[k]==b[k],k
    for k,v in a['code'].items():
        if suite=='harbor'and k in ('tournament25.py','bench25.py','lab25.py','locked25.py')and v!=b['code'][k]:
            assert v==sha(HD/k) and b['code'][k]==sha(D/k)
            if k=='tournament25.py':
                assert (HD/k).read_text().split('def run(a):')[0]==(D/k).read_text().split('def run(a):')[0]
        else:assert v==b['code'][k],k
    splits=Counter((m['split'],m['family'])for m in b['maps'])
    data=[]
    for j,m in enumerate(b['maps']):
        group=[r for r in b['rows'] if r['map']==m['id']]
        assert len(group)==(7 if j<10 else 5)
        for r in group:
            role=r['role'];own=(role==-1);pub=(j<10);peer=r['partner']
            typ='self' if own else 'rule' if peer in RULES else 'ppo' if peer.startswith('live')else 'bc'
            key='public'if pub else'new'
            weight=((2 if own else 3)if pub else 1)/7/5/splits[m['split'],m['family']]/(1 if own else len(group)-1)
            data.append((j,m['family'],key,typ,role,weight))
    ids,fam,part,typ,role,w=map(np.array,zip(*data))
    assert len(ids)==120 and abs(w.sum()-1)<1e-10
    p,q=(np.array([r['orders']for r in v['rows']])for v in (a,b))
    diff=q-p
    rng=np.random.default_rng(625443)
    bs=rng.integers(16,size=(20,6000,16),dtype=np.int16)
    def stat(ix):
        if not ix.any():return None
        mass=w[ix];portion=mass.sum();mass=mass/portion
        old=float(mass@p[ix].mean(1));new=float(mass@q[ix].mean(1));g=diff[ix]
        delta=new-old
        boot=np.zeros(bs.shape[1])
        for j in np.unique(ids[ix]):
            z=ids[ix]==j
            boot+=(mass[z]@g[z])[bs[j]].mean(1)
        return dict(base=old,new=new,delta=delta,weighted=portion*delta,limits=np.quantile(boot,[.025,.975]).tolist(),
            n=g.size,wins=int((g>0).sum()),losses=int((g<0).sum()),ties=int((g==0).sum()),zeros=[int((s[ix]==0).sum())for s in (p,q)])
    own=typ=='self';pub=ids<10
    blocks={'overall':stat(ids>=0),'self':stat(pub&own),'cross':stat(pub&~own),'transfer':stat(~pub)}
    for area,which in [('public',pub),('new',~pub)]:
        for c,x in [('self',own),('cross',~own),('rule',typ=='rule'),('learned',~own&(typ!='rule')),('ppo',typ=='ppo'),('bc',typ=='bc'),('role0',role==0),('role1',role==1)]:
            if np.any(which&x):blocks[area+'_'+c]=stat(which&x)
        for name in sorted(set(fam)):blocks[area+'_'+name]=stat(which&(fam==name)&~own)
    for k in ('base','new'):
        assert abs((blocks['self'][k]*2+blocks['cross'][k]*3+blocks['transfer'][k]*2)/7-blocks['overall'][k])<1e-8
    maps=[]
    for j,m in enumerate(b['maps']):
        use=ids==j
        maps.append(dict(name=m['id'],family=m['family'],split=m['split'],self=stat(use&own),cross=stat(use&~own),
            rule=stat(use&(typ=='rule')),learned=stat(use&~own&(typ!='rule')),details=[dict(peer=r['partner'],role=r['role'],base=float(p[jj].mean()),new=float(q[jj].mean()))for jj,r in enumerate(b['rows'])if use[jj]]))
    out=dict(tag=tag,suite=suite,source=sha(__file__),anchor=a['archive'],archive=b['archive'],conditions=120,blocks=blocks,maps=maps,old_cost=scores(a),new_cost=scores(b))
    save(R/'logs'/f'{tag}-{suite}-vs-{base}.json',out)
    print(tag,suite,flush=True)
    for name,v in blocks.items():
        if name in ('overall','self','cross','transfer','new_self','new_cross','public_learned','new_learned','public_rule','new_rule'):
            print(name,*np.round([v['base'],v['new'],v['delta'],*v['limits']],4),v['zeros'],flush=True)
    if verbose:
        for j,d in enumerate(maps):print(j,*[round(d[k]['delta'],3) if d[k]else '-' for k in ['self','cross','rule','learned']])
    print('cost',*(str(k)+'='+str(round(v,2)) for k,v in out['new_cost'].items()))
    return out
if __name__=='__main__':compare(*sys.argv[1:])
