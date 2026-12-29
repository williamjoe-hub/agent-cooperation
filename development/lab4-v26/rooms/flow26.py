"""Describe observed changes in the development trajectories. Not part of inference."""
from b26 import *
from paired26 import school
def breakdown(tr):
    x=tr.reshape(-1,400,tr.shape[-1])
    use=lambda j:x[:,:,j]
    award=use(10)
    collision=(use(12)!=0)|(use(13)!=0)
    def count(q):return q.sum(axis=1)
    def role(s):
        hand=use(2+s);next_hand=use(8+s);tile=use(16+s)
        changed=hand!=next_hand
        pick=(hand==1)&(next_hand==3)
        release=(hand==3)&(next_hand==1)
        pot=(tile==6)|(tile==32)
        return dict(ingredients=count(pick&(tile==9)),deposits=count(release&pot),stocked=count(release&~pot),
                    pickups=count(pick&(tile!=9)),plated=count((hand==5)&(next_hand==9)),
                    served=count((hand==9)&(next_hand==1)&(tile==17)),moves=count(use(14+s)==0),
                    changes=count(changed),blocked=count(use(12+s)!=0))
    both={}
    for i,label in enumerate(['agent','partner']):
        for tag,y in role(i).items():both[label+'_'+tag]=y
    assert np.array_equal(both['agent_served']+both['partner_served'],count(award))
    first=np.where(award.any(1),np.argmax(award,axis=1)+1,401)
    event=(award>0)
    idx=np.arange(1,401)
    wait=idx-np.maximum.accumulate(event*idx,axis=1)
    return dict(orders=count(award),first_order=first,max_gap=wait.max(1),collision=count(collision),
                both_still=count((use(14)!=0)&(use(15)!=0)),**both)
def run(path):
    guard(4200)
    out=W/path
    tag=read(out/'freeze.json')['tag']
    seen={}
    for group in ('dev','teachers','rehearsal'):
        p=W/'studies'/group
        for old in sorted((p/'base').glob('9-*.npz')):
            if available()<4200:guard(4200)
            cur=p/tag/old.name
            key=(group,old.stem[2:])
            pair=[]
            for f in (old,cur):
                with np.load(f,allow_pickle=False) as z:d=breakdown(z['tr'])
                recorded=np.array(read(f.with_suffix('.json'))['orders']).ravel()
                assert np.array_equal(recorded,d['orders'])
                pair.append(d)
            seen[key]=pair
    def subtotal(parts):
        res={}
        for k in next(iter(parts.values()))[0]:
            x,y=[np.concatenate([r[i][k]for r in parts.values()])for i in (0,1)]
            res[k]=[round(float(v.mean()),4)for v in (x,y,y-x)]
        return dict(episodes=len(x),metrics=res)
    result={}
    for tag in ['joint','warm-start','imitation','rule','other-ppo','raw','all','joint+warm']:
        parts={k:p for k,p in seen.items()if tag=='all' or school(k[1])==tag or
            (tag=='joint+warm' and school(k[1])in ('joint','warm-start'))}
        if parts:
            q=subtotal(parts);result[tag]=q
            print(tag,q["episodes"],{k:q['metrics'][k]for k in ['orders','first_order','collision','agent_served','partner_served','agent_pickups','partner_pickups']},flush=True)
    save(out/'flow.json',dict(description='Per-episode means of recorded development trajectories before, after and difference. First order uses 401 if none. A collision means an attempted move to a traversable square was blocked by the other player.',groups=result))
if __name__=='__main__':run(sys.argv[1])

