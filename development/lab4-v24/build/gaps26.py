"""Where did the orders go? Replay both chefs in public cross-play."""
from lab24 import *
from allow24 import guard
import argparse
def run(args):
    src=R/'base' if args.tag=='base' else R/'candidates'/args.tag/'src'
    sys.path.insert(0,str(src))
    from submission import Agent
    from dynamics import initial,decode,step,encode
    from core import kitchen
    from scratchbench24 import Actor
    stamp=freeze(src)
    agent=Agent(src)
    for m in args.maps:
        spec=public()[m];k=kitchen(initial(spec,0))
        for name in args.peers:
            raw=name.startswith(('scratch','wide','serve','supply'))
            values=[]
            for fol in (D/'scratchtest'/args.tag,D/'pressure'/args.tag,D/'bench'/args.tag,D/'records/outside',D/'records/base',D/'pressure/base'):
                f=fol/f'{m}_{name}.json'
                if f.is_file():values.append(f)
            if not values:continue
            data=read(values[0])
            out=D/'gaps'/args.tag/values[0].name
            if out.exists():continue
            if raw:seeds=[data['seed']+791*m+7919*j for j in range(data['n'])]
            else:seeds=[data['seed']+767*m+10739*j for j in range(len(data['orders'][0]))]
            N=len(seeds)
            trace=np.zeros((2,N,400,24),'<i2')
            score=np.zeros((2,N),int);guard(1760)
            for i in [0,1]:
                obs=[initial(spec,s)for s in seeds]
                for row in obs[1::2]:row['players'].reverse()
                agent.reset([x+i+1 for x in seeds],i)
                peer=(Actor if raw else lambda m,n,s,j:opponent(n,m,s,j))(m,name,[x+2-i for x in seeds],1-i)
                zs=[encode(k,y)for y in obs]
                for t in range(400):
                    ua,va=agent.act_batch(obs),peer.act_batch(obs)
                    for j,(z,a,b)in enumerate(zip(zs,ua,va)):
                        y,r=step(k,z,*((b,a)if i else(a,b)))
                        e=agent.sessions[j];s,q=z[i],z[1-i];h,g=z[2+i],z[3-i]
                        row=trace[i,j,t];row[:12]=(s,q,h,g,z[4][0],z[4][-1],a,b,y[2+i],y[3-i],r,len(z[5]))
                        row[12:16]=(k.moves[s][a]//4!=y[i]//4,k.moves[q][b]//4!=y[1-i]//4,s//4==y[i]//4,q//4==y[1-i]//4)
                        row[16:18]=(s//4+(-k.w,k.w,1,-1)[s%4],q//4+(-k.w,k.w,1,-1)[q%4])
                        row[18:20]=(getattr(getattr(e,'record24',None),'last',-1),getattr(getattr(e,'track24',None),'win',0))
                        for v,(x,u)in enumerate(z[5][:4]):row[20+v]=x+u*128
                        score[i,j]+=r
                        zs[j]=y;obs[j]=decode(k,y,t+1)
            out.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(out.with_suffix('.npz'),tr=trace)
            ok=np.array_equal(score,data['orders'])
            if args.tag in values[0].parts and not ok:raise ValueError((m,name,values[0],score,data['orders']))
            save(out,dict(archive=stamp,script=sha(__file__),orders=score.tolist(),seeds=seeds,source=str(values[0].relative_to(D)),w=k.w,check=ok))
            print(m,name,score.sum(),ok,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('maps',nargs='+',type=int);p.add_argument('--peers',nargs='+',required=True)
    run(p.parse_args())

