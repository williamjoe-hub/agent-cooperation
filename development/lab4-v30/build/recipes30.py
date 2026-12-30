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

DORY=dict(COVE,sail=2,twin=('pistachio',8,24,5),festival={3:0})
POLICY['dory']=DORY

def steering(base,routes):
    keys=('helm30.py','pierroute30.py')+tuple('helm30_'+key+'.npz' for key in sorted({v[0]for v in routes.values()}))
    anchor='    if m in choices and e.response.unseen:'
    text=f"""    helm_routes={routes!r}
    if m in helm_routes and e.response.unseen:
        import helm30
        return helm30.apply_trip(e,o,old,m,helm_routes[m])
"""+anchor
    return dict(base,extra=base.get('extra',())+keys,changes=base.get('changes',())+(('profile29.py',anchor,text),))

EMBER=steering(DORY,{2:('marble10400',1,14)})
POLICY['ember']=EMBER

def captains(base,routes,macro):
    keys=('helm30.py','pierroute30.py','junction30.py','fender30.py')
    keys+=tuple('helm30_'+name+'.npz'for name in sorted({v[0]for v in routes.values()}))
    anchor='    if m in choices and e.response.unseen:'
    text=f"""    voyages={routes!r}
    if m in voyages and e.response.unseen:
        import helm30, junction30
        cfg=voyages[m]
        e.guarded=cfg[3]
        actor=junction30 if m in {tuple(macro)!r} else helm30
        return actor.apply_trip(e,o,old,m,cfg)
"""+anchor
    pre='    def act(self, obs):'
    post='''    def act(self, obs):
        import fender30
        a=self.original30(obs)
        return fender30.protect(self,obs,a,getattr(self,"guarded",0))

    def original30(self, obs):'''
    patches=(('profile29.py',anchor,text),('submission.py',pre,post))
    return dict(base,extra=base.get('extra',())+keys,changes=base.get('changes',())+patches)

FJORD=captains(DORY,{2:('marble10400',1,14,2),3:('jasmine8000',1,14,2)},(3,))
POLICY['fjord']=FJORD

def routing(base,routes,*,services=None,aisle=-1):
    # Each switch belongs to one episode. Shared model data are immutable.
    choices={m:(name,mix,style)for m,(name,mix,style,actor)in routes.items()}
    actors={m:actor for m,(*_,actor)in routes.items()}
    units=set(actors.values());layers=base.get('changes',())
    if services:units.add('strait30')
    if 'odyssey30' in units:units.add('wake30')
    if 'transit30' in units:units.update(('wake30','transitmap30'))
    if 'light30' in units:units.update(('wake30','almanac30'))
    if 'wheel30' in units:units.add('wheelgeo30')
    if 'galley30' in units:units.add('wake30')
    if 'wake30' in units:units.add('strait30')
    if 'strait30' in units:units.add('junction30')
    units.update(('helm30','pierroute30'))
    models={c[0]for c in choices.values()}
    anchor='    if m in choices and e.response.unseen:'
    if routes:
        group=sorted(set(actors.values()))
        text=f"""    available={choices!r}
    if e.response.unseen and m in available and len(e.k.pots)==2 and len(e.k.onions)==len(e.k.plates)==len(e.k.goals)==1:
        import {', '.join(group)}
        method={{{', '.join(str(i)+':'+method for i,method in sorted(actors.items()))}}}[m]
        return method.apply_trip(e,o,old,m,available[m])
"""+anchor
        layers+=(('profile29.py',anchor,text),)
    act='    def act(self, obs):'
    if services:
        units.add('wood30')
        models.update(c[0]for c in services.values())
        call=f"""    def act(self, obs):
        if self.surface24 in {tuple(services)!r}:
            import wood30
            return wood30.play(self,obs,Episode.rest30,{services!r})
        return self.rest30(obs)

    def rest30(self, obs):"""
        layers+=(('submission.py',act,call),)
    if aisle>=0:
        units.add('lockway30')
        call=f"""    def act(self, obs):
        a=self.ordinary30(obs)
        if self.surface24 is None:
            import lockway30
            return lockway30.protect(self,obs,a,{aisle})
        return a

    def ordinary30(self, obs):"""
        layers+=(('submission.py',act,call),)
    ring_models={name for name,mix,style,actor in routes.values() if actor=='wheel30'}
    extra=base.get('extra',())+tuple(sorted(m+'.py'for m in units))+tuple(('wheel30_' if name in ring_models else 'helm30_')+name+'.npz'for name in sorted(models))
    if 'light30' in units:extra+=('almanac30.npz',)
    return dict(base,extra=extra,changes=layers)
LAGUNA=routing(DORY,{2:('azalea11000',1,14,'helm30'),3:('petal4500',1,14,'junction30')})
POLICY['laguna']=LAGUNA


def pastry(base,name='puff'):
    keys=('pastry30.py',f'duet30_{name}.npz')
    anchor='        lifetime25.prepare(self)'
    call=anchor+f'''
        if self.surface24==3:
            import pastry30
            pastry30.select(self,obs,{name!r})'''
    return dict(base,extra=base.get('extra',())+keys,changes=base.get('changes',())+(('submission.py',anchor,call),))

NEPTUNE=pastry(routing(DORY,{2:('mangrove4400',1,14,'strait30'),3:('seaglass3',1,14,'strait30')}))
POLICY['neptune']=NEPTUNE


def berry(base, settings):
    act='    def act(self, obs):'
    new=f'''    def act(self, obs):
        if self.surface24 in {tuple(settings)!r}:
            import berry30
            return berry30.play(self,obs,Episode.before_berry,{settings!r})
        return self.before_berry(obs)

    def before_berry(self, obs):'''
    models=tuple('helm30_'+u[0]+'.npz'for u in settings.values())
    extra=tuple(dict.fromkeys(base.get('extra',())+('berry30.py','helm30.py','pierroute30.py','junction30.py','strait30.py')+models))
    return dict(base,extra=extra,changes=base.get('changes',())+(('submission.py',act,new),))
GROVE={0:('mangrove4400',1,14,'strait30'),2:('mangrove4400',1,14,'strait30'),3:('seaglass3',1,14,'strait30')}
CLOVE={9:('bayou6750',1,965,21)}
PEARL=berry(pastry(routing(DORY,GROVE)),CLOVE)
POLICY['pearl']=PEARL

# A recurrent event history on new open layouts. All other map switches stay fixed.
WIND={**GROVE,0:('orca5400',1,14,'wake30')}
QUARTZ=berry(pastry(routing(DORY,WIND)),CLOVE)
POLICY['quartz']=QUARTZ


# Extended m7 openings, measured with the same observable board key as Dory.
STILL=('still30','b53504444752d8df1da250fca4bc205d69ee7e28acb5efbd7f13a01111d2bfa7')
def revised(base,routes,table=STILL):
    return dict(pastry(routing(base,routes)),anchors30=table)
REEF=revised(DORY,WIND)
POLICY['reef30']=REEF

# Rebuilt ring policy, no change on any other layout.
DELTA_RING={**WIND,1:('carousel9200',1,14,'wheel30')}
SURF=revised(DORY,DELTA_RING)
POLICY['surf']=SURF

# Two independently scored snapshots averaged within the same learned representation.
TROPICS={**WIND,1:('atoll4',1,14,'wheel30')}
TROPIC=revised(DORY,TROPICS)
POLICY['tropic']=TROPIC

# Learned layout selection with a bounded exact check before changing a plan.
def orchard(base,name='nashi',mode=0):
    before='from selfanchor26 import Team'
    after=f'''from selfanchor26 import Team as PriorPlanner30
class Team(PriorPlanner30):
    def pair(self,obs):
        import grocer30
        return grocer30.enhance(self,obs,super().pair(obs),{name!r},{mode})'''
    return dict(base,extra=base.get('extra',())+('orchardplan30.py','grocer30.py','grocer30_'+name+'.npz'),
                changes=base.get('changes',())+(('submission.py',before,after),))
LIGHTS={**TROPICS,3:('goldleaf2',1,14,'odyssey30')}
PALMA=orchard(revised(DORY,LIGHTS))
POLICY['palma']=PALMA


LAGOON={**LIGHTS,0:('argonaut10200',1,14,'odyssey30')}
POLICY['lagoon30']=orchard(revised(DORY,LAGOON))

POMELO={**LAGOON,3:TROPICS[3]}
POLICY['pomelo']=orchard(revised(DORY,POMELO))
