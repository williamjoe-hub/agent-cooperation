"""Paired summaries for diagnostic and exact public matches."""
import sys,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
def summarize(tag,*modes):
    first=D/tag
    groups={}
    for path in sorted(first.glob('*-'+modes[0]+'.json')):
        name=path.stem[:-len(modes[0])-1]
        rows=[];extra=[];trace=[];backup=None
        for mode in modes:
            file=first/(name+'-'+mode+'.json')
            if not file.exists():break
            row=json.loads(file.read_bytes())
            seeds=row['seeds']
            if backup is None:backup=seeds
            assert seeds==backup
            rows.append(row['orders'])
            extra.append([np.mean([sum(a.values())for a in row.get('calls',[{}])]),np.mean([sum(a.values())for a in row.get('calls',[{}])if a]or[0])])
            if 'stats'in row:trace.append(np.mean(row['stats'],0))
        if len(rows)<len(modes):continue
        table=np.array(rows);groups[name]=table
        print(name,table.shape[1],np.round(table.mean(1),3).tolist(),'zero',np.count_nonzero(table==0,axis=1).tolist(),end=' ')
        if trace:print('traffic',np.round(np.array(trace)[:,14],1).tolist(),'held',np.round(np.array(trace)[:,7:13],2).tolist())
        else:print('used',np.round(np.array(extra)[:,0],1).tolist())
    if not groups:return
    vals=np.hstack(list(groups.values()))
    print('n',vals.shape[1],'modes',modes)
    print('order',vals.sum(1).tolist(), 'mean',vals.mean(1).round(4).tolist(),'wins',(vals>vals[0]).sum(1).tolist(),'loss',(vals<vals[0]).sum(1).tolist(),'sd',vals.std(1).round(3).tolist())
if __name__=='__main__':summarize(*sys.argv[1:])
