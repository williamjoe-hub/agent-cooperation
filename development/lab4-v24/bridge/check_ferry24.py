from replay24 import *
from ferrymodel import *
def run(groups,tag,m,n=4,trace=False,preset=None):
    f=PRESETS[tag]if preset is None else preset
    for group in groups:
        rows=[]
        for job in jobs(group,m,n):
            start=time.time()
            data=cached(*job,None,True)
            k=kitchen(initial(data['map'],0))
            def supply_side(z,i,t):return supply(k,z,i,t,f)
            def receive_side(z,i,t):return receive(k,z,i,t,f)
            trial=counter(data,[supply_side,receive_side],save_trace=trace)
            if trace:
                with gzip.open(D/f"trace-boat{tag}{m}-{job[1]}.json.gz","wt")as fp:json.dump(trial,fp,default=int)
            for row in trial:row.pop("trace")
            rows.extend(trial)
            print(job[0],job[1],summarize(trial)[1:],round(time.time()-start,2),flush=True)
        print(tag,m,group,summarize(rows),flush=True)
        save(D/f"boat{tag}-{m}-{group}.json",dict(archive=BASE,rows=rows))
if __name__=='__main__':
    for tag in sys.argv[1].split(','):
        for m in sys.argv[2].split(','):run(sys.argv[3].split(','),tag,m,int(sys.argv[4]),'trace'in sys.argv)

