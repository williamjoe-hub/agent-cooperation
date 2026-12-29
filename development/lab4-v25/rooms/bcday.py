"""Evaluate simple physical task division against independently trained BC chefs."""
from drive import *
import gallery,fork
def simulate(name,dose,n,record=False):
    data,traces=source(name)
    seeds=data['seeds'][:n];k=kitchen(initial(MAP,2))
    scores=[];records=[]
    base=int(dose==-1)
    for i in(0,1):
        peer=partner(name,[s+2-i for s in seeds],1-i)
        active=traces[i*len(data['seeds']):i*len(data['seeds'])+n]
        units=[gallery.Planner(dose%1000000)if dose<1000000 else fork.Planner(dose-1000000)for _ in seeds]
        z=[restore(tr[0],i)for tr in active]
        totals=[0]*n;last=[4]*n;rows=[[]for _ in seeds]
        cuts=[400 if base else 18 for tr in active]
        for t in range(400):
            obs=[decode(k,u,t)for u in z]
            vs=peer.act_batch(obs)
            for j,v in enumerate(vs):
                line=active[j][t];x=z[j]
                if t<cuts[j]:
                    assert x==restore(line,i)and v==line[7],(name,i,t,j,x,v,line)
                    if line[9]is not None:units[j].watch(k,x,i,last[j])
                    u=line[6]
                else:
                    units[j].watch(k,x,i,last[j])
                    u=units[j].act(k,x,i,400-t)
                    if u is None:u=4
                y,d=turn(k,x,i,u,v)
                if record:rows[j].append((x[i],x[1-i],x[2+i],x[3-i],x[4],x[5],u,v,d,None,getattr(units[j],'goal',0)))
                z[j]=y;last[j]=u;totals[j]+=d
        scores+=totals;records+=rows
    return scores,records
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag');ap.add_argument('--names',nargs='+',default=['amber','opal','slate'])
    ap.add_argument('--modes',nargs='+',type=int,default=[-1,0,45,1003084])
    ap.add_argument('--n',type=int,default=5);ap.add_argument('--trace',action='store_true')
    args=ap.parse_args()
    names=[n for g in args.names for n in SETS.get(g,(g,))]
    matrices=[]
    for name in names:
        data=source(name)[0];count=len(data['seeds']);n=args.n
        before=data['orders'][:n]+data['orders'][count:count+n]
        vals=[before];tic=time.monotonic()
        for mode in args.modes:
            guard(3200)
            f=D/args.tag/f'{name}-bcday_{mode}.json'
            if f.exists():v=read(f)['orders']
            else:
                v,tr=simulate(name,mode,n,args.trace)
                if args.trace:pack(f.with_suffix('.gz'),tr)
                save(f,dict(orders=v,roles=[0,1],seeds=data['seeds'][:n]))
            vals.append(v)
        mat=np.array(vals)
        print(name,mat.sum(1).tolist(),(mat==0).sum(1).tolist(),round(time.monotonic()-tic,1),mem(),flush=True);matrices.append(mat)
    combined=np.hstack(matrices)
    print(['base',*args.modes],combined.sum(1).tolist(),combined.mean(1).round(4).tolist(),flush=True)

