"""Alternative dispatch choices for a connected kitchen and an uncertain partner."""
from functools import lru_cache
from cross import serve, retreat
from robust import intent, alone, STATIC, WANDER, COORDINATED
from hatch import provision

@lru_cache(256)
def locations(k):
    return {p: (min(k.link[p,o] for o in k.onions), min(k.link[p,b] for b in k.plates),
                min(k.link[p,g] for g in k.goals), min(k.link[o,p] for o in k.onions))
            for p in k.pots}

PARAMS = {
    'a':(3,3,0.38,6,0),
    'b':(12,5,0.52,8,1),
    'c':(-3,5,0.62,4,1),
    'd':(0,1,0.13,3,0),
    'e':(-9,1,1,2,1),
    'f':(8,1,0.2,14,0),
}

def aim(actor,z,mode):
    k=actor.k;i=actor.i;s,q,h,v,timers,items=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    d,ln=k.dist,k.link
    early,progress,bias,patience,precise=PARAMS[mode]
    st=locations(k)
    loaded=[(p,t) for p,t in zip(k.pots,timers) if t>20]
    active=[(p,t) for p,t in zip(k.pots,timers) if t<=20]
    if h==9:
        return min(k.goals,key=lambda g:d[g][s])
    if h==5 and active:
        return min(active,key=lambda x:max(d[x[0]][s],x[1]+1)+0.18*x[1]+0.65*st[x[0]][2])[0]
    if h==3 and loaded:
        def score(u):
            p,t=u
            cost=d[p][s]+progress*(t-21)+bias*(st[p][0]+st[p][3]+0.4*st[p][2])
            if v==3 and t==21 and d[p][q]<d[p][s] and actor.stuck<patience:cost+=10
            return cost
        return min(loaded,key=score)[0]
    if h!=1:
        if h==3 and active and (v==5 and actor.stuck<patience or actor.close):
            return min(active,key=lambda x:d[x[0]][s]+x[1])[0]
        choices=[c for c in k.counters if c not in dict(items)]
        if h==3 and choices:
            return min(choices,key=lambda c:d[c][s]+0.55*min(ln[c,p] for p in k.pots)+0.45*min(ln[c,b] for b in k.plates))
        return min(choices,key=lambda c:d[c][s],default=None)
    soups=[c for c,a in items if a==9]
    if soups:return min(soups,key=lambda c:d[c][s])
    if active:
        dishes=k.plates+tuple(c for c,a in items if a==5)
        choices=[]
        for p,t in active:
            for b in dishes:
                eta=d[b][s]+ln[b,p]
                if v==5 and len(active)==1 and actor.stuck<patience and d[p][q] <= eta+3:
                    continue
                if t<=eta+early or t==0 or not loaded and len(active)==1 or actor.n>351:
                    choices.append((max(eta,t+1)+0.62*st[p][2]+0.18*t,b))
        if choices:return min(choices)[1]
    if loaded:
        sources=k.onions+tuple(c for c,a in items if a==3)
        options=[(d[c][s]+(0.9 if precise else 0.45)*ln[c,p]+bias*st[p][3]+progress*(t-21),c)
                 for p,t in loaded for c in sources]
        return min(options)[1]
    if v==5 and actor.stuck<patience:
        return min(k.onions,key=lambda c:d[c][s])
    return min(k.plates,key=lambda c:d[c][s])

def navigate(actor,z,goal,style):
    if goal is None:return 4
    i,k=actor.i,actor.k
    s,q,h=z[i],z[1-i],z[2+i]
    a=k.first[goal][s]
    if goal in k.pots and h==5:
        timer=z[4][k.pots.index(goal)]
        a=serve(k,goal,s,timer)[s]
        if timer and a==5:return 4
    if a==5:return 5
    if actor.avoid and actor.avoid[0]==goal:
        fallback=k.detour(s,actor.avoid[1],goal)
        if fallback>=0:a=fallback
        else:actor.avoid=None
    else: actor.avoid=None
    new=k.moves[s][a]//4
    blocked=new==q//4
    if blocked or actor.cycles>2:
        alt=k.detour(s,q//4,goal)
        if alt>=0 and (blocked or alt!=a):
            if k.ring:actor.avoid=(goal,q//4)
            return alt
        if blocked and (actor.jams>=1 or actor.cycles>1):
            return retreat(k,s,q//4)
    return a

def act(actor,z,mode):
    k,i=actor.k,actor.i
    s,q,h,v=z[i],z[1-i],z[2+i],z[3-i]
    old=getattr(actor,'before',None)
    if old is None:
        actor.avoid=None
        actor.counts={}
        actor.n=0
        actor.jams=actor.stuck=actor.cycles=0
        actor.close=False
    else:
        actor.stuck=actor.stuck+1 if old[3-i]==v else 0
        actor.jams=actor.jams+1 if s//4==old[i]//4 else 0
        if z[2:4]!=old[2:4]:actor.counts.clear()
        actor.close=old[3-i]==5 and v==9
    actor.before=z;actor.n=actor.generic.n
    key=z[:2]
    actor.cycles=actor.counts.get(key,0)
    actor.counts[key]=actor.cycles+1
    if mode=='solo':
        block=q//4 if actor.jams>1 or actor.generic.mode==STATIC else -1
        actions=alone(k,block,(s,h,z[4],z[5]),min(118,401-actor.n))
        if actions:
            a=actions[0]
            if k.moves[s][a]//4==q//4 and actor.jams>=2:return retreat(k,s,q//4)
            return a
        mode='a'
    goal=aim(actor,z,mode)
    return navigate(actor,z,goal,mode)

def try_policy(actor,z,mode):
    actor.custom=False
    if actor.k.bridge:return provision(actor,z)
    if mode in ('persist','combine','defend','delayed'):
        from adaptive import pick
        a=pick(actor,z,mode)
        actor.custom=a is not None
        return a
    if mode in ('fast','firm','short','future','fit'):
        from commit import choose
        a=choose(actor,z,mode)
        actor.custom=a is not None
        return a
    if mode in ('guard','careful','stall','early','pinch'):
        from traffic import protect
        a=protect(actor,z,mode)
        actor.custom=a is not None
        return a
    alt=actor.generic
    if mode.startswith('match') and actor.special and alt.n>12 and alt.mode<COORDINATED:
        n=alt.n-1
        pred=alt.pred_error*0.008/(1-0.992**n)
        target=int(mode[5:])/100
        if pred<target and pred<alt.error+(0 if target<.25 else .035):
            actor.custom=True
            old=alt.mode
            alt.mode=COORDINATED+alt.option
            alt.plan=getattr(actor,'saved',[])
            result=alt.choose(z,401-alt.n)
            actor.saved=alt.plan.copy()
            alt.mode=old
            return result
    if mode.startswith('match'):return None
    if any(len(actor.k.dist[c])!=len(actor.k.moves) for c in actor.k.onions+actor.k.goals+actor.k.plates+actor.k.pots):return None
    if actor.special and alt.error>0.19 and alt.mode<COORDINATED:
        if mode in ('plan','wall','always','low','greed','wall20','wall26','wall38','walk','walk30'):
            if mode in ('plan','wall') and alt.error<=.315:return None
            if mode.endswith(('20','26','38','30')) and alt.error<=int(mode[-2:])*.01:return None
            if mode=='greed':
                from core import Controller
                from dynamics import decode
                return alt.ctrl.act(decode(actor.k,z,alt.n-1),actor.i)
            old=alt.mode
            if mode.startswith('wall'):alt.mode=STATIC
            if mode.startswith('walk'):alt.mode=STATIC if alt.repeats>=1 else WANDER
            if mode=='always':alt.mode=WANDER
            if mode=='low' and alt.mode<STATIC:alt.mode=WANDER
            # provision normally clears alt.plan, so retain a private copy for this trial
            alt.plan,alt.solo=getattr(actor,'saved',([],[]))
            result=alt.choose(z,401-alt.n)
            actor.saved=(alt.plan.copy(),alt.solo.copy())
            alt.mode=old
            return result
        actor.custom=True
        return act(actor,z,mode)
    return None
