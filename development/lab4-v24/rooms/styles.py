"""Style evidence of development runs."""
from pathlib import Path
import sys,json,numpy as np
D=Path(__file__).resolve().parent
def collect(d,mode,*samples):
    print(mode,*samples,flush=True)
    for name in ('balanced','patient','delivery','amber','delta','lagoon','opal','kiwi','lime','slate','bronze','quartz','pg19_0','pg20_0','pg22_0','pg24_1','pg24_2'):
        traj=[]
        for path in (D/d).glob(name+'-'+mode+'.t*.json'):traj+=json.loads(path.read_bytes())
        if not traj:continue
        val=np.asarray([sum(t[8]for t in a)for a in traj])
        print(name, len(traj),round(val.mean(),3),end=' ')
        for j in samples:
            use=np.asarray([sum(bool(t[9])for t in a[:j])/j for a in traj])
            pb=np.asarray([a[j][-2] or [1/7]*7 for a in traj])
            lp=np.asarray([a[j][-1] or [-1]*6 for a in traj])
            pred=np.bincount(np.argmax(lp,axis=1),minlength=6)
            print(f'{use.mean():.2f}',round(pb[:,-1].mean(),2),pred.tolist(),np.round(np.mean(lp[:,3:],axis=0)/max(1,min(j,90+max(0,min(j-90,170))//3)),2).tolist(),end=' ')
        print()
if __name__=='__main__':collect(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
