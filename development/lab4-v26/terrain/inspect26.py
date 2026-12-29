"""Describe failure cases in the frozen paired panel, without further fitting."""
from trial_final26 import *
from collections import Counter,defaultdict
from statistics import mean
from cmp import kind

def describe(k,tr,i):
    stats=Counter()
    runs=Counter()
    def streak(name,yes):
        if yes:
            runs[name]+=1
            stats[name]+=1
            stats[name+'_max']=max(stats[name+'_max'],runs[name])
        else:runs[name]=0
    def event(name):
        stats[name]+=1
    for t,row in enumerate(tr):
        s,q,h,v=row[i],row[1-i],row[i+2],row[3-i]
        timers,items,a,b,order=row[4:9]
        assert a in range(6)and b in range(6)
        if order:stats['delivered']+=order
        streak('gap',order==0)
        streak('ready',min(timers)==0)
        streak('both_ready',max(timers)==0)
        streak('double_plate',h==v==5 and max(timers)>20)
        streak('stock',len(items)>0)
        if t+1==len(tr):break
        after=tr[t+1]
        progress=bool(order)
        for actor,name,action in ((i,'us',a),(1-i,'them',b)):
            p=row[actor];w=row[actor+2]
            u=after[actor];x=after[actor+2]
            streak(name+'_blocked',action<4 and k.moves[p][action]//4!=u//4)
            streak(name+'_waiting',p//4==u//4 and w==x)
            streak(name+'_same_inventory',w==x)
            if w==x:continue
            c=p//4+(-k.w,k.w,1,-1)[p%4]
            if c in k.counters:
                event(name+'_counter')
            elif c in k.pots:
                progress=True
                if w==5 and x==9:event(name+'_plate')
                if w==3 and x==1:event(name+'_fill')
            elif c in k.goals:
                progress=True
                event(name+'_serve')
        streak('no_progress',not progress)
    return stats

def firstdiff(k,ref,cand,i):
    t=next((t for t,(a,b)in enumerate(zip(ref,cand)) if a[6]!=b[6]),None)
    if t is None:return None
    watch=mod.Watch()
    ready=False
    for n,row in enumerate(ref[:t+1]):
        if not ready:
            ready=not row[9]
            continue
        watch.update(k,row[:6],i)
        watch.available()
        watch.last=row[6]
    return dict(t=t,own=row[2+i],peer=row[3-i],pot=list(row[4]),stock=len(row[5]),dry=watch.dry,
        jammed=watch.jammed,backlog=watch.backlog,still=watch.still,silent=watch.silent,
        peer_hand=watch.peer_hand,miss=min(watch.fail),available=watch.available(),
        fail_rate=round(min(watch.fail)/max(watch.t,1),3),risk=watch.risk,emergency=watch.emergency)

def collect():
    files=sorted((D/'samples'/TAG).glob('*.dat'))
    records=[]
    for file in files:
        j=int(file.name[:3])
        if not(192<=j<256 or 508<=j<700 or 700<=j<796 or 803<=j<899):continue
        d=read(file);prev=read(D/'samples'/'v25'/file.name)
        k=core.kitchen(make(j,1)[0][0])
        route='terminal'if critical(k)else {0:'open',1:'ring',2:'bottleneck',3:'ordinary'}.get(area(k),'other')
        for i,(tr,old) in enumerate(zip(d['traces'],prev['traces'])):
            assert d['n']==1
            x=prev['scores'][i];y=d['scores'][i]
            r=describe(k,old,i);s=describe(k,tr,i)
            assert r['delivered']==x and s['delivered']==y,(j,i,d['who'],r['delivered'],x,s['delivered'],y)
            records.append(dict(j=j,role=i,route=route,actor=d['who'],learned=kind(d['who'])!='rule',
                trained=d['who']in ('pro','adjusted'),base=x,score=y,delta=y-x,
                panel='stress'if 508<=j<700 else 'confirmation'if j<256 else 'new',
                old=dict(r),new=dict(s),first=firstdiff(k,old,tr,i)))
    return records

def aggregate(records):
    summary={}
    fields=('ready','both_ready','no_progress_max','gap_max','us_waiting','them_waiting','us_blocked','them_blocked','us_fill','them_fill','us_serve','them_serve','double_plate','us_counter','them_counter')
    for route in ('terminal','ordinary','bottleneck','ring','open'):
        for sample in ('main','stress'):
            selected=[x for x in records if x['route']==route and x['learned'] and (x['panel']=='stress')==(sample=='stress')]
            if not selected:continue
            out={}
            for key,subset in [('all',selected),('wins',[x for x in selected if x['delta']>0]),('losses',[x for x in selected if x['delta']<0])]:
                if not subset:continue
                values={}
                for name in ('old','new'):
                    values[name]={m:round(mean(v[name].get(m,0)for v in subset),3)for m in fields}
                values['change']={m:round(values['new'][m]-values['old'][m],3)for m in fields}
                changed=[v['first']for v in subset if v['first']]
                values['first']={m:round(mean(v[m]for v in changed),3)for m in ('t','dry','jammed','backlog','silent','peer_hand','fail_rate')}if changed else {}
                values['n']=len(subset)
                values['changed']=len(changed)
                values['orders']=sum(v['delta']for v in subset)
                values['severe_loss']=sum(v['delta']<=-4 for v in subset)
                values['large_win']=sum(v['delta']>=4 for v in subset)
                values['floor_before']=sum(v['base']<=3 for v in subset)
                values['floor_after']=sum(v['score']<=3 for v in subset)
                out[key]=values
                if key=='all':
                    print(route,sample,len(subset),values['orders'],values['changed'],values['floor_before'],values['floor_after'],values['change'],flush=True)
            summary[route+'_'+sample]=out
    return summary
if __name__=='__main__':
    frozen()
    rows=collect()
    assert len(rows)==624,len(rows)
    out=aggregate(rows)
    (D/'audit'/f'{TAG}-events.json').write_text(json.dumps(dict(summary=out,games=rows),indent=1),encoding='utf8')



