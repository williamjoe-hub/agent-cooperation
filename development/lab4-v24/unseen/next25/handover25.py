"""Release large, now unused joint-opening tables once the entire batch has diverged."""
import team,pair22,swarmteam,transfer8,exact
import rapid25,express25,carriage25

def released(agent):
    slots=agent.sessions
    if not slots or any(e is None or e.active or e.k.bridge or not e.response.unseen for e in slots):return False
    if getattr(slots[0],'cleared25',False):return False
    slots[0].cleared25=True
    for f in (team._graph,team._choices,team._progress,team._deadline,team._segment,team._follow,
              team._route,team._relay,team._approach,pair22.extras,pair22.tables,
              swarmteam._potential,transfer8.graph,transfer8.trade,exact.records):
        f.cache_clear()
    return True

def prepare(e):
    if e.response.unseen and not e.k.bridge:
        express25.enable(e)
        rapid25.enable(e)

def choose(e,obs,old):
    return carriage25.choose(e,obs,old)

