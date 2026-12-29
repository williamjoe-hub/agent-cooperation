"""Specialize the hot cooperative rollout kernels without changing transition order."""
from lab24 import *
import pace24
def transition(s,rob):
    s=s.replace("from dynamics import ", "from dynamics import advance17, ",1)
    if rob:
        old='            nxt, r = step(k, state, *((b, a) if i else (a, b)))'
        key='nxt'
    else:
        old='            new, r = step(k, state, *((a, b) if not i else (b, a)))'
        key='new'
    assert s.count(old)==1
    s=s.replace(old,"""            if a != 5 and b != 5:
                ms, mq = k.moves[s][a], k.moves[q][b]
                if ms//4 == mq//4 or (ms//4 == q//4 and mq//4 == s//4):
                    ms, mq = (s & ~3) | (ms & 3), (q & ~3) | (mq & 3)
                p0,p1 = (mq,ms) if i else (ms,mq)
                DEST = (p0,p1,state[2],state[3],advance17(state[4]),state[5])
                r = 0
            else:
                DEST, r = step(k, state, b, a) if i else step(k, state, a, b)""".replace("DEST",key))
    return s
def rewrite_r(s):
    # Cache the purpose of a trip independently from the other cook's pose.
    s=pace24.robust(s)
    a=s.index('    d = k.dist',s.index('def goal24'))
    b=s.index('class Planner(Cross)',a)
    body='''    if not k.feed and not items and len(timers)==2:
        return direct24(k, s, h, peer_plate, timers[0], timers[1], mode)
''' + s[a:b]
    body+='''@lru_cache(12288)
def constants24(k,s,rev):
    def val(c):
        return k.dist[c].get(s,100000)
    def near(group):
        ans=None;score=100000
        for c in group:
            v=val(c)
            if v<score or v==score and ans is not None and ((c>ans)if rev else(c<ans)):
                ans=c;score=v
        return ans,score
    p,q=k.pots
    return (p,q,val(p),val(q),near(k.counters)[0],near(k.goals)[0],near(k.onions),
        tuple((c,val(c),k.link[c,p],k.link[c,q]) for c in k.plates if val(c)<100000))

def direct24(k,s,h,peer_plate,a,b,mode):
    rev=mode==1
    p,q,dp,dq,f,g,onion,plates=constants24(k,s,rev)
    if h==9:return g
    margin,progress,pref=TRAITS[mode]
    if h==3 or h==5:
        if h==3:
            x=(progress*(a-21)+(k.pot_cost[p]*.6 if pref else 0))+dp if a>20 else 200000
            y=(progress*(b-21)+(k.pot_cost[q]*.6 if pref else 0))+dq if b>20 else 200000
        else:
            x=.4*a+dp if a<=20 else 200000
            y=.4*b+dq if b<=20 else 200000
        if x>=100000 and y>=100000:return f
        if x==y:return max(p,q) if rev else min(p,q)
        return p if x<y else q
    need=a>20 or b>20
    best,d=onion if need else (None,100000)
    d+=2
    if (a<=20 or b<=20) and not peer_plate and pref!=2:
        for c,v,l0,l1 in plates:
            if not need or (a<=20 and a-v-l0<=margin) or (b<=20 and b-v-l1<=margin):
                if v-16<d or v-16==d and ((c>best) if rev else(c<best)):
                    best=c;d=v-16
    return best

'''
    s=s[:a]+body+s[b:]
    old='@lru_cache(4096)\ndef plan(k, i, z, style, remaining, depth, width, stage):'
    s=s.replace(old,'''def plan(k, i, z, style, remaining, depth, width, stage):
    return search24(k,i,z,style,min(remaining,1+depth),depth,width,stage)


@lru_cache(4096)
def search24(k, i, z, style, remaining, depth, width, stage):''')
    return transition(s,True)
def rewrite_c(s):
    s=pace24.cross(s)
    s=s.replace('@lru_cache(maxsize=4096)\ndef cached_search(','''def cached_search(k,role,style,state,remaining,horizon,beam,cost,preference,terminal,stage):
    return final24(k,role,style,state,min(remaining,1+horizon),horizon,beam,cost,preference,terminal,stage)


@lru_cache(maxsize=4096)
def final24(''')
    return transition(s,False)
if __name__=='__main__':
    out=D/'hurry'
    out.mkdir(exist_ok=True)
    for key,fn in (('cross',rewrite_c),('robust',rewrite_r)):
        source=R/'base'/(key+'.py')
        generated=fn(source.read_text('utf8'))
        compile(generated,key+'.py','exec')
        (out/(key+'.py')).write_text(generated,encoding='utf8')

