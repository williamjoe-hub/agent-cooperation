"""Per-frame attribution of CPU time to nested inference calls and cyclic GC."""
import expense25 as ex
from collections import Counter
from functools import wraps
import json,gc,sys,time,importlib
import robust,cross,express25,rapid25,carriage25,sprint12,terrain22
def trace(j,partner,model,role,n=16):
    label=f'{j}-{role}-{partner}-{model}-{n}'
    ex.D=ex.D/'trace'
    ex.D.mkdir(exist_ok=True,parents=True)
    stack=[]
    gc_stack=[]
    frames=[]
    counters=Counter()
    current=Counter()
    calls=Counter()
    post=Counter()
    total=Counter()
    groups={}
    names={}
    def tick(gc_phase,meta):
        if gc_phase=='start':
            gc_stack.append(time.perf_counter())
            return
        if not gc_stack:return
        dt=time.perf_counter()-gc_stack.pop()
        if stack:
            stack[-1]+=dt
            current['gc'+str(meta['generation'])]+=dt
            calls['gc'+str(meta['generation'])]+=1
    gc.callbacks.append(tick)
    def tap(obj,key,name,frame=False,style=False):
        original=getattr(obj,key)
        @wraps(original)
        def monitored(*a,**kw):
            if frame:
                current.clear()
            stack.append(0.)
            start=time.perf_counter()
            result=original(*a,**kw)
            raw=time.perf_counter()-start
            dt=raw-stack.pop()
            if stack:stack[-1]+=raw
            tag=name+str(a[2])if style else name
            calls[tag]+=1
            current[tag]+=dt
            if frame:
                if len(frames)>=20:post.update(current)
                total.update(current)
                frames.append(dict(current))
            return result
        for m in ('cache_info','cache_clear'):
            if hasattr(original,m):setattr(monitored,m,getattr(original,m))
        setattr(obj,key,monitored)
    for obj,key,name in [
        (ex.lastcall24,'choose','lastcall'),(ex.freight24,'attempt','freight'),(ex.freight24,'search','oldsearch'),
        (ex.freight24,'project','project'),(sprint12,'choose','sprint'),(robust.Robust,'choose','robust'),
        (robust,'plan','robust.plan'),(robust,'alone','robust.alone'),(cross.Cross,'policy','cross'),
        (terrain22,'choose','terrain'),(carriage25,'search','carriage'),(ex.submission.Episode,'act','outer')
    ]:tap(obj,key,name)
    tap(rapid25,'solve','rapid-',style=True)
    tap(express25,'solve','express-',style=True)
    tap(ex.submission.Agent,'act_batch','misc',frame=True)
    try:ex.sample(j,role,n,model,partner,True)
    finally:gc.callbacks.remove(tick)
    peaks=sorted(((sum(c.values()),i,c)for i,c in enumerate(frames)if i>=20),reverse=True)[:20]
    print('post',round(sum(post.values()),4))
    for key,s in post.most_common():
        if s>.005:print(key,calls[key],round(s,4),round(total[key],4))
    for seconds,t,d in peaks[:8]:
        print(t,round(seconds,4),[(k,round(z,4))for k,z in Counter(d).most_common(3)])
    out=dict(j=j,role=role,partner=partner,variant=model,calls=dict(calls),total=dict(total),post=dict(post),frames=frames)
    (ex.D/f'{label}.json').write_text(json.dumps(out),encoding='utf8')
if __name__=='__main__':trace(int(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])if len(sys.argv)>5 else 16)
