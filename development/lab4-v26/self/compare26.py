"""Summarize paired replays with maps as the resampling unit."""
from pairreport26 import *
def paired(folder,previous):
    data=calc(folder,True)
    groups={}
    for file in sorted(folder.glob('*.json')):
        row=json.loads(file.read_text())
        old=json.loads((previous/file.name).read_text())
        assert row['initial']==old['initial']and row['seeds']==old['seeds']
        assert row['old']==old['base']['score']
        assert row['delta']==[v-u for u,v in zip(row['old'],row['base']['score'])]
        groups.setdefault(row['f'],[]).append(row)
    cases=[r for group in groups.values()for r in group]
    new_time=np.array([r['base']['total']for r in cases])
    new_peak=np.array([r['base']['peak']for r in cases])
    old_time=np.array([r['old_total']for r in cases])
    old_peak=np.array([r['old_peak']for r in cases])
    vec=np.asarray([np.mean(r['delta'])for r in cases])
    n=len(vec);rng=np.random.default_rng(29871209)
    bootstrap=[]
    for family,rows in groups.items():
        sample=np.asarray([np.mean(r['delta']) for r in rows])
        bootstrap.append(rng.choice(sample,(20000,len(rows)),replace=True).sum(1))
    bounds=np.quantile(np.sum(bootstrap,axis=0)/n,[.025,.975]).tolist()
    extra=dict(
        mean_old=float(old_time.mean()),mean_new=float(new_time.mean()),
        mean_extra=float((new_time-old_time).mean()),max_extra=float((new_time-old_time).max()),
        mean_extra_on_old_above20=float((new_time-old_time)[old_time>=20].mean())if np.any(old_time>=20)else None,
        mean_peak_old=float(old_peak.mean()),mean_peak_new=float(new_peak.mean()),
        max_peak_old=float(old_peak.max()),max_peak_new=float(new_peak.max()),
        max_total_old=float(old_time.max()),max_total_new=float(new_time.max()),
        positive_maps=int((vec>0).sum()),negative_maps=int((vec<0).sum()),
        mean_increment=float(vec.mean()),map_stratified_CI95=bounds)
    r=cases[int(new_peak.argmax())]
    extra['worst_step']=[r['j'],r['base']['worst']]
    r=cases[int(new_time.argmax())]
    extra['worst_total']=[r['j'],r['old_total'],r['base']['total']]
    data['timings']=extra
    print('timings',extra)
    (WORK/(folder.name+'-paired.json')).write_text(json.dumps(data,indent=1))
if __name__=='__main__':
 paired(WORK/sys.argv[1],WORK/sys.argv[2])

