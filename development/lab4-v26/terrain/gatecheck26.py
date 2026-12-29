"""Post-selection replay on the existing panels. No additional maps, training or tuning."""
import os
os.environ['TERRAIN_BUNDLE']='release'
os.environ['TERRAIN_TAG']='focused26'
from trial_final26 import *
from report import rows,result
original_choose=mod.choose

def focus(k):
    branch=area(k)
    return branch==2 or branch==3 and critical(k)

def focused(e,o,old,solver=mod.plan):
    if e.surface24 is not None or not e.response.unseen or e.active or e.k.bridge:
        return old(e,o)
    if focus(e.k):return original_choose(e,o,old,solver)
    return old(e,o)

def verify(start,end,count):
    data=list(rows(TAG,start,end))
    assert len(data)==count,(len(data),count)
    ticks=0
    for path in sorted((RAW/TAG).glob('*.dat')):
        j=int(path.name[:3])
        if not start<=j<end:continue
        d=read(path)
        k=core.kitchen(make(j,1)[0][0])
        expected=read(RAW/('shore26'if focus(k)else CONTROL)/path.name)
        match(d,expected)
        ticks+=800
    assert ticks==400*count,(ticks,count)
    summary={}
    for key,filt in [('all',lambda _:True),('rule',lambda v:v['class']=='rule'),('learned',lambda v:v['class']!='rule'),('trained',lambda v:v['class'] in ('ppo','mlp'))]:
        selected=[v for v in data if filt(v)]
        if not selected:continue
        q=result(selected,True)
        summary[key]=q
        print('FOCUSED',start,end,key,q['games'],q['baseline'],q['candidate'],q['orders'],q['mean_delta'],q.get('map_bootstrap95'),flush=True)
    return dict(ticks=ticks,summary=summary,pairs=data)

if __name__=='__main__':
    mod.choose=focused
    for jobs,peers in [('192:256','coach1,blind5'),('192:224','pro'),('224:256','adjusted'),
                       ('probes','coach,coach2,blind3'),('700:796:4','hold2,pro'),('803:899:4','hold4,pro')]:
        work(jobs,peers,1)
        purge()
    panels={label:verify(start,end,n)for label,start,end,n in [('confirmation',192,256,384),('terminal_stress',508,700,48),('new_rooms',700,796,96),('new_rings',803,899,96)]}
    total=sum(p['ticks']for p in panels.values())
    record=dict(route='area(k) == 2 or (area(k) == 3 and critical(k))',post_selection=True,verified_ticks=total,panels=panels)
    (D/'audit'/'focused26.json').write_text(json.dumps(record,indent=1),encoding='utf8')
    print('MATCH',total,flush=True)

