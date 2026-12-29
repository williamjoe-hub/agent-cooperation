"""Post-training review with the identical starts used for other development policy options."""
from priority27 import *
for s in sys.argv[1:]:
    guard(3420)
    v=read(train27.ACT/s/'done.json')
    m=v['config']['m']
    sweep(m,[s])
    compare(m,n=3)
