"""Frozen choices by candidate. Only in-game observations select a route at runtime."""
from recipes29 import ISLET
COVE=dict(ISLET,lean=1,quay=True,
    layouts={0:('meadow2000',1,6),1:('shoal4800',1,9),2:('summitpass1200',1,16)},
    joint=('summitpass1200',),
    opener={4:('depot6800',0,0,12,1),9:('lock5600',0,0,11,1)},
    advance=(4,9),pantry={4:23},
    response={0:('frost',17,10,0)},
    stand={10:5,12:5,13:5},meal={None:3,5:2,6:2,7:3,9:3})
POLICY={'cove':COVE}
