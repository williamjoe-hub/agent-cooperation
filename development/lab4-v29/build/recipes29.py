"""Rebuild recipes use public layouts, task options, and names of locally trained policies."""
REEF=dict(
    handoff=('jetty3850','harborlight1750'),
    layouts={0:('lighthouse1920',1,6),1:('shoal4800',1,1)},
    opener={6:('birch840',0,21,1,1)},
    divider=('3200',4),
    routes={7:('copper',8,0)},
)
ISLET=dict(
    anchors=True,profile=True,handoff=REEF['handoff'],
    layouts={0:('meadow2000',1,6),1:('shoal4800',1,13),3:('cliff1200',2,1)},
    opener={9:('lock5600',0,0,1,1)},advance=(9,),
    routes={7:('silver',8,0)},
)
MARINA=dict(
    anchors=True,profile=True,handoff=ISLET['handoff'],
    layouts={0:('meadow2000',1,6)},
    opener={4:('depot4000',0,0,13,1),6:('portico2400',0,0,12,1),9:('lock5600',0,0,11,1)},
    advance=(4,6,9),pantry={4:23},
    steering={7:('lane1200',1,0)},
    routes={7:('silver',8,0)},response={0:('frost',17,10,0)},
    meal={None:3,5:2,6:2,7:3,9:3},stand={10:5,12:5,13:5},
)
RECIPES={'reef':REEF,'islet':ISLET,'marina':MARINA}

