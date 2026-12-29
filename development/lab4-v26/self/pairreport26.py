from setup26 import *
from collections import Counter
def calc(path,publish=False):
    rows=sorted((json.loads(f.read_text()) for f in path.glob('*.json')),key=lambda r:r['j'])
    if not rows:return
    summary={}
    for label in sorted(set(r['f']for r in rows))+['all']:
        rs=[r for r in rows if label in ('all',r['f'])]
        before=np.asarray([r['old']for r in rs],np.int32)
        after=np.asarray([r['base']['score']for r in rs],np.int32)
        delta=after-before
        changed=np.asarray([r['change']for r in rs],np.int32)<400
        vals=lambda tag:[r['base'][tag]for r in rs]
        def limits(x):
            return [round(float(v),4)for v in (np.mean(x),np.max(x))]
        n=len(rs)*16
        worst=max(rs,key=lambda r:r['base']['peak'])
        group=dict(maps=len(rs),episodes=n,prev=float(before.mean()),new=float(after.mean()),gain=float(delta.mean()),
             wins=int(np.sum(delta>0)),losses=int(np.sum(delta<0)),equal_changes=int(np.sum((delta==0)&changed)),
             max_gain=int(np.max(delta)),total_gain=int(delta.sum()),map_gains={r['j']:sum(r['delta']) for r in rs if any(r['delta'])},
             dual_cpu=limits(vals('total')),dual_peak=limits(vals('peak')),single_peak=limits(np.ravel(vals('split_peak'))),
             worst_case=[worst['j'],worst['base']['worst']],peak_mem=int(max(vals('resident'))),peak_private=int(max(q[-1]for q in vals('mem'))))
        print(label,'n',n,'old',round(group['prev'],4),'new',round(group['new'],4),'gain',round(group['gain'],4),group['map_gains'],'loss',group['losses'],'equal changes',group['equal_changes'],'cpu',group['dual_cpu'],'peak',group['dual_peak'],'worst',group['worst_case'])
        if label=='all':
            print('single peak',group['single_peak'],'mem',group['peak_private'])
        summary[label]=group
    if publish:
        (WORK/(path.name+'-report.json')).write_text(json.dumps(summary,indent=1))
    return summary
if __name__=='__main__':calc(WORK/sys.argv[1],True)

