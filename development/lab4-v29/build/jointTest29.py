"""Accelerate geometry experiments with a proposed per-map assignment model."""
import journey29,joint29,styleTest29
def install(submission,args):
    orig=journey29.act
    def action(a,z,t,policy,view):
        if len(policy[0])!=1152:return orig(a,z,t,policy,view)
        move=a.move(z,t)if a.pick>=0 else -1
        if move>=0:return move
        x,h=a.features(z,t)
        y=joint29.values(a.k,x,h,policy,view)
        k=int(y.argmax())
        if ((a.tail>=3 and a.tail%4==3) or (a.empty>=28 and a.empty%5==3) or (a.blocked>=7 and t%5==0)):
            y[k]-=100;alt=int(y.argmax())
            if h[alt]>-40:k=alt
        a.pick=k;a.tick=t
        u=a.move(z,t)
        return u if u>=0 else 4
    journey29.act=action
    journey29.Pilot=joint29.Planner
    journey29.values=joint29.values
    styleTest29.install(submission,args)

