from baseline import *
from inspect_routes import get
import team,swarmteam,exact,fast24b,early24 as opening24
def test(m,variant,verbose=False):
    clean()
    for fn in vars(opening24).values():
        if hasattr(fn,'cache_clear'):fn.cache_clear()
    fast24b.solve.cache_clear();fast24b._opening.cache_clear()
    r,k,starts,_=get(m)
    cls=opening24.Team if variant else Team
    swarmteam.original=team.solve
    ts=[cls(r['opt'])for _ in starts]
    zs=starts[:]
    output=[];times=[];counts=[];wall=[]
    for t in range(3):
        obs=[decode(k,z,t)for z in zs]
        a=time.process_time();b=time.perf_counter()
        pairs=[u.pair(o)for u,o in zip(ts,obs)]
        times.append(time.process_time()-a);wall.append(time.perf_counter()-b)
        zs=[step(k,z,*p)[0]for z,p in zip(zs,pairs)]
        output.append(pairs);counts.append(sum(bool(getattr(u,"pending",None))for u in ts))
    output.extend(u.actions for u in ts)
    print('open',m,int(variant),'defer',*counts,'wall',*[round(x,3)for x in wall],'cpu',*[round(x,3)for x in times],'mem',mem(),flush=True)
    return output,times,wall,counts
if __name__=='__main__':
    stats={}
    for j,k in enumerate(sys.argv[1:]):
        while avail()<1150:time.sleep(6)
        m=int(k)
        out=[None,None]
        for mode in [j%2,1-j%2]:
            out[mode]=test(m,mode)
        assert out[0][0]==out[1][0],m
        stats[m]=[v[1:]for v in out]
        print('SAME',m,'cpu',round(out[1][1][0]/out[0][1][0],4),'peak',round(max(out[1][1])/max(out[0][1]),4),flush=True)
        (D/'early2.json').write_text(json.dumps(stats))
