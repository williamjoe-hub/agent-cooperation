"""Stabilise independent routes while preserving the original model for a consistent partner."""
from traffic import corridor, protect
from commit import choose
from robust import COORDINATED, STATIC

def pick(actor,z,mode):
    alt=actor.generic
    if not actor.special or alt.mode>=COORDINATED:
        return None
    area=corridor(actor.k)
    if not area or (area==1 and len(actor.k.floor)<12):return None
    # Retain an agreed target despite small slips, but discard predictions if the
    # next tile is occupied or an interaction/position differs from the plan.
    if area==1 and mode in ('persist','combine') and .09<alt.error<=.315:
        return choose(actor,z,'firm')
    if area==1 and mode=='persist':return None
    if mode in ('combine','defend') and alt.changes>.085*alt.n and alt.n>=38:return None
    if mode=='defend' and (alt.n<30 or alt.error<.40):return None
    if mode=='delayed' and (alt.n<32 or alt.error<=.37):return None
    return protect(actor,z)

