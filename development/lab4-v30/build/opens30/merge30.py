"""Check arbitrary public geometry openings against existing Dory plans and merge exact trajectories."""
from check30 import *
import hashlib,sync12

def selected(k,board,extra=()):
    from pathlib import Path
    packages=['skills','extra10','cycle12','shortcuts24','anchors29']
    sets=[load_library(SRC/(p+'.npz')).get(board,())for p in packages]
    def run(z):
        q=connect(k,z,sets[0])
        for j,pool in enumerate(sets[1:],1):
            if pool:q=(sync12 if j==2 else routes10).improve(k,z,q,pool)
        if extra:q=routes10.improve(k,z,q,extra)
        return q
    return run

def replay(k,z,plan):
    meals=[]
    for j,a in enumerate(plan[:400],1):
        z,r=step(k,z,*a);meals.extend([j]*r)
    return meals

def augment(m,files,record,archive):
    k,board=spec(m);goal={5:13,6:17,7:15,9:14}[m]
    plan=selected(k,board)
    prior=covered(m)
    allcases={}
    for name in files:
        for poses,cmd,d in readrows(name):
            for p in poses:
                if p in prior or p in allcases:continue
                z=(*p,1,1,(23,23),())
                old=replay(k,z,plan(z))
                if len(old)>=goal:continue
                path=[divmod(ord(c)-48,6)for c in cmd];new=replay(k,z,path)
                assert len(new)==goal and new[-1]==d
                allcases[p]=(cmd,old,new)
    if not allcases:
        return
    # Only store one path per initial position with relevant headings retained.
    entries={}
    for p,(cmd,old,new) in allcases.items():
        motions=[divmod(ord(c)-48,6)for c in cmd]
        target=tuple(q if next(a[j]for a in motions if a[j]!=4)==5 else -(q//4) for j,q in enumerate(p))
        if target not in entries:entries[target]=p
    index=next((i for i in range(len(archive)//4) if tuple(map(tuple,archive['board'+str(i)].tolist()))==board),len(archive)//4)
    n=len(entries); a=np.full((n,400),28,'u1');order=np.full((n,30),999,'i2'); pos=np.zeros((n,2),'i2')
    for i,p in enumerate(entries.values()):
        cmd,old,new=allcases[p];pos[i]=p
        a[i,:len(cmd)]=[ord(x)-48 for x in cmd];order[i,:len(new)]=new
    for key,x in [('move',a),('poses',pos),('orders',order)]:
        name=key+str(index)
        archive[name]=np.concatenate([archive[name],x]) if name in archive else x
    archive['board'+str(index)]=np.asarray(board,'i2')
    record[str(m)]=dict(added_entries=n,prior=len(prior),new_cases=len(allcases),new_total=len(prior)+len(allcases),starts=[[u,v,len(old),len(new),new[-1]] for (u,v),(cmd,old,new)in allcases.items()])
    print('m',m,'prior',len(prior),'entries added',n,'changed',len(allcases),'prior/new',collections.Counter((len(o),len(q))for _,o,q in allcases.values()))
def make(name,sources):
    with np.load(SRC/'anchors29.npz',allow_pickle=False)as old: archive={key:old[key]for key in old.files}
    record={}
    for m,files in sources.items():augment(m,files,record,archive)
    np.savez_compressed(name,**archive)
    for s,row in record.items():
        m=int(s);k,board=spec(m);combo=load_library(name)[board];base=selected(k,board);variant=selected(k,board,combo)
        known=covered(m,('shortcuts24',name));assert len(known)==row['new_total'],(s,len(known),row['new_total'])
        for u,v,x,y,d in row['starts']:
            z=(u,v,1,1,(23,23),())
            assert len(replay(k,z,base(z)))==x
            assert len(replay(k,z,variant(z)))==y
    record['sha256']=hashlib.sha256(name.read_bytes()).hexdigest()
    print('size',name.stat().st_size,'sha256',record['sha256'])
    name.with_suffix('.json').write_text(json.dumps(record,indent=1))
if __name__=='__main__':
    src={7:[next(HERE.glob('m7_43ps-45p-20o-44s_*.json'))]}
    for arg in sys.argv[2:]:
        tag=Path(arg)
        m=json.loads(tag.read_text())['m']
        src.setdefault(m,[]).append(tag)
    make(HERE/sys.argv[1],src)
