"""Annotate the unmodified nominal policy with episode-local visible motion features."""
from nominal import respond
from nominal import frozen
from life import Guard
import flight24

def dispatch(e,o,gate,prior,book,mode):
    if not hasattr(e,'xray'):
        g=e.xray=Guard()
        g.streak=0
    g=e.xray;s=e.sense24;r=e.track24;w=e.record24
    g.watch(e.k,s.previous,e.role,s.last)
    a=prior(e,o,gate)
    level,scratch=frozen.style(e)
    p=flight24.profile(e,s,r)
    x,y,best,best2,raw,vote=w.stat.features()
    # Record only visible-state summaries needed to evaluate later prefix cuts.
    def quant(x):
        return int(round(x*1000))
    e.inputX=[r.t,int(gate),level,int(scratch),quant(p[4]),quant(p[5]),quant(vote),
              quant(x),quant(max(r.fit.cum[3:])/max(1,r.fit.n)),w.fed,w.held,w.sold,w.cups,
              w.since,r.drought,g.reader.hand,g.reader.still,g.time_since_sale,
              g.sales,min(s.loss),quant(s.prob[6]),quant(raw)]
    return a

