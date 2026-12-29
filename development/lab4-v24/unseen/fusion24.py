"""Offline wrapper, equivalent to the proposed integration."""
import circuit24,station24
MODE=0
class History:
    def __init__(self):
        self.c=circuit24.History()
        self.s=station24.History()
        self.a=4
def attempt(k,z,i,r,h):
    r.c.a=r.a;r.s.a=r.a
    circuit24.MODE=MODE
    x=circuit24.attempt(k,z,i,r.c,h)
    if x is None:return station24.attempt(k,z,i,r.s,h)
    return x
def choose(e,obs,old):
    circuit24.MODE=MODE
    return circuit24.choose(e,obs,lambda e,o:station24.choose(e,o,old))
