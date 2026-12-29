"""Separate the supply-oriented and independent cook from the same observable prefix."""
from spoke import cut
from fork import Planner as Warm
from gallery import Planner as Serve
def policy(k,tr,mode):
    v=mode%100
    at,p=cut(k,tr,v%10)
    th=(.5,.3,.7,.2,.82,.1,.55,.45,.35,.4)[v//10]
    return at,(mode//100,p,th)
def Planner(settings):
    mode,prob,threshold=settings
    if prob>threshold:return Serve(mode//10000000000)
    return Warm(mode%10000000000)

