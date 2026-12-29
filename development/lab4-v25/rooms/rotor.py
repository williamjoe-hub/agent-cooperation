"""Development registration and selective handoff."""
from judgement import Signals,Track,expected,classify,input_row
from dynamo import Planner
OPTION=3
DEPS=('judgement.py','signals.py','dynamo.py','polish.py','forge.py','alloy.py','steam.py','cascade.py','voyage.py','kiln.py','fit/motion2.npz')
def branch(option,prob):
    thresh=(.49,.25,.74,.12,.89,.01,.33,.61,.50,.50)[option//100%10]
    warm=(0,253,353,453,153,43,4053,45,0,0)[option//1000%10]
    strong=(4053,45,42,58,5053,43,53,3,0,49)[option//10%10]
    return strong if prob>thresh else warm
def policy(k,tr,mode):
    from markers import cut
    t,p=cut(k,tr,mode%10)
    return t,branch(mode,p)
def action(e,o,gate,prior):
    t=e.track24.t
    if not hasattr(e,'rotor25'):
        e.rotor25=Planner(0)
        e.rotor25.signals=Signals();e.rotor25.decide=Track(OPTION%10)
        e.rotor25.mode25=None;e.observe25=0
    unit=e.rotor25;s=e.sense24
    z=s.previous;i=e.role;k=e.k
    unit.watch(k,z,i,s.last)
    if unit.mode25 is None:
        unit.signals.watch(k,z,i,s.last)
        if not expected(t):return prior
        row=input_row(e,gate)
        prob=unit.decide.choice(row,classify(unit.signals,row))
        if prob is None:return prior
        mode=branch(OPTION,prob)
        unit.mode25=mode
        unit.start=unit.kind=mode%10;unit.switch=mode//100%10;unit.request=mode//1000%10
        unit.option=mode
        e.observe25=mode+1
    e.take25=True
    u=unit.act(k,z,i,o['remaining'])
    return 4 if u is None else u

