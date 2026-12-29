"""Additional partners kept outside the offline policy inputs."""
from audit24 import *
import bench24
from lab24 import localpeer
import circuit24
import stove_safe24 as stove24
import ferry_late24 as ferry24
bench24.panel=localpeer
groups.update(fresh=['amber','opal','slate','jade','lake','ocean'])
def compare(layout,n,a):
    module={'2':circuit24,'3':stove24,'8':ferry24,'h':ferry24}[layout]
    rows=[]
    for job in jobs('fresh',layout,n):
        Episode.act=old
        before=cached(*job,a)
        Episode.act=with_policy(module);bench24.old=Episode.act
        try:after=play(*job,agent=a,save_trace=False,echo=False)
        finally:bench24.old=old;Episode.act=old
        src=before['runs'];dst=after['runs']
        result=[dict(peer=job[1],role=r['role'],idx=r['slot'],left=r['left'],old=r['score'],new=s['score'])for r,s in zip(src,dst)]
        rows.extend(result)
        print(job[0],job[1],summarize(result)[0],flush=True)
    save(D/f'fresh-{layout}.json',dict(rows=rows,archive=BASE))
    print('fresh',layout,summarize(rows),flush=True)
if __name__=='__main__':
    a=newagent()
    for layout in sys.argv[1].split(','):compare(layout,int(sys.argv[2]),a)

