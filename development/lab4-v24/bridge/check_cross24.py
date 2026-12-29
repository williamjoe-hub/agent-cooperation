from replay24 import *
from cross24 import *
def vectors(tag):
    rows=[r.split()for r in (D/(tag+'.txt')).read_text().splitlines()]
    return [tuple(map(float,w[3:]))for w in rows]
def vector(config):
    if config=='-':return None
    key,idx=config.split(':')
    return vectors(key)[int(idx)]
def run(groups,tag,m,n,left,right,trace=False):
    f=[vector(left),vector(right)]
    reg=int(left.startswith("trainH")or left.startswith("trainLeftG"))
    def factory(k,side,i,j):
        if f[side] is None:return None
        session=Relay()
        return lambda z,i,t:session.act(k,z,i,t,f[side],reg)
    for group in groups:
        rows=[]
        for job in jobs(group,m,n):
            start=time.time()
            data=cached(*job,None,True)
            trial=counter(data,[None,None],save_trace=trace,factory=factory)
            if trace:
                with gzip.open(D/f"trace-{tag}{m}-{job[1]}.json.gz","wt")as fp:json.dump(trial,fp,default=int)
            for row in trial:row.pop("trace")
            rows.extend(trial)
            print(job[0],job[1],summarize(trial)[1:],round(time.time()-start,2),flush=True)
        print(tag,m,group,summarize(rows),flush=True)
        save(D/f"{tag}-{m}-{group}.json",dict(archive=BASE,rows=rows,L=left,R=right))
if __name__=='__main__':
    for m in sys.argv[2].split(','):run(sys.argv[3].split(','),sys.argv[1],m,int(sys.argv[4]),sys.argv[5],sys.argv[6],'trace'in sys.argv)

