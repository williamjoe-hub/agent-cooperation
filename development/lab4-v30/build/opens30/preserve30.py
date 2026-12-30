"""Build an alternative set of openings that retains the original joint movements as long as possible."""
from merge30 import *
import time
def readnpz(tag):
    with np.load(HERE/(tag+'.npz'))as f:return {tuple(p):bytes(c)for p,c in zip(f['starts'].tolist(),f['commands'])}
def build(out,source='prefix30',pad=False):
    m=7;k,board=spec(m);base=readnpz('prefix_starts');new=readnpz(source)
    with np.load(SRC/'anchors29.npz',allow_pickle=False)as f:archive={key:f[key] for key in f.files}
    i=next(i for i in range(len(archive)//4) if tuple(map(tuple,archive['board'+str(i)].tolist()))==board)
    entries={}
    for p,cmd in sorted(new.items()):
        pair=tuple(divmod(a,6) for a in cmd[:30])
        goals=tuple(q if next(a[j]for a in pair if a[j]!=4)==5 else -(q//4) for j,q in enumerate(p))
        if goals not in entries:entries[goals]=(p,cmd)
        else:assert entries[goals][1]==cmd
    n=len(entries);a=np.full((n,400),28,'u1');order=np.full((n,30),999,'i2');pos=np.zeros((n,2),'i2')
    for j,(p,cmd)in enumerate(entries.values()):
        z=(*p,1,1,(23,23),())
        q=replay(k,z,[divmod(c,6)for c in cmd])
        if pad and q[-1]<400:
            cmd=cmd[:q[-1]-1]+bytes([28])*(400-q[-1])+bytes([cmd[q[-1]-1]])
            q=replay(k,z,[divmod(c,6)for c in cmd]);assert q[-1]==400
        assert len(q)==15;pos[j]=p;a[j]=np.frombuffer(cmd,'u1');order[j,:len(q)]=q
    for key,x in [('move',a),('poses',pos),('orders',order)]:
        name=key+str(i);archive[name]=np.concatenate([archive[name],x])
    np.savez_compressed(out,**archive)
    sig=hashlib.sha256(out.read_bytes()).hexdigest()
    print('anchors',len(entries),'bytes',out.stat().st_size,'sha',sig,flush=True)
    old=covered(m);total=covered(m,('shortcuts24',out));assert total-old==set(new)
    pool=load_library(out)[board];counts=collections.Counter();finish=collections.Counter();rows=[];timer=time.perf_counter()
    changedByRole=[0,0];rewards=[]
    for p,cmd in sorted(base.items()):
        z=(*p,1,1,(23,23),())
        q=connect(k,z,pool);ds=replay(k,z,q)
        assert len(ds)==15 and ds[-1]<=400,(p,ds)
        finish[ds[-1]]+=1
        first=next((j for j,(c,a)in enumerate(zip(cmd,q))if divmod(c,6)!=a),400);counts[first]+=1
        for j in range(2):changedByRole[j]+=int(divmod(cmd[0],6)[j]!=q[0][j])
        rows.append([*p,14,15,ds[-1]]);rewards.append(sum(ds)/15)
    print('verify',len(rows),'in',round(time.perf_counter()-timer,1),'first diff',dict(sorted(counts.items())),'first turns',changedByRole,'finish',dict(finish),'mean',round(float(np.mean(rewards)),2),flush=True)
    out.with_suffix('.json').write_text(json.dumps({'sha256':sig,str(m):dict(added_entries=n,prior=len(old),new_cases=len(rows),new_total=len(total),starts=rows,first_diff=dict(counts),finish=dict(finish))},indent=1))
if __name__=='__main__':build(HERE/sys.argv[1],*sys.argv[2:])
