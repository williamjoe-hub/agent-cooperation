"""Geometry-conditioned procedural controllers, operating on a frozen audit manifest."""
import stage28 as s
from stage28 import *
REPLY={1:('shade',.54,64),7:('crest',.40,2)}
ENSEMBLE={**DELTA['policies'],1:('silica',7,0),6:('turquoise',8,1),7:('lilac',5,0),9:('zenith',210,1)}
GALE={**DELTA,'policies':ENSEMBLE,'reply':REPLY,'coral':{**BAY,3:('lighthouse',1920,2,8)},'split':True,'lantern':(3,)}
CASES['gale']=GALE
def protocol(cfg):
    files,edits=collect(cfg)
    def patch(n,s):
        data=s.encode('utf8')if isinstance(s,str)else s
        files[n]=data;edits[n]=digest(data)
    def code(n):return files[n].decode('utf8')
    if cfg.get('split'):
        # In a narrow kitchen where the plate trips and onion trips favor
        # opposite pots, keep the route planner's assignment for this round.
        v=code('tides27.py')
        key='    if m not in config:return old(e,o)'
        assert v.count(key)==1
        v=v.replace(key,key+'''
    if m==2:
        from paths27 import skew,costs
        if skew(e.k) and min(a[1] for a in costs(e.k)[3])<8:return old(e,o)''')
        patch('tides27.py',v)
    if cfg.get('lantern'):
        f=D27/'act/lantern28.npz'
        assert sha(f)==read(f.with_suffix('.json'))['sha']
        patch(f.name,f.read_bytes())
        patch('pilot28.py',source('pilot28').replace("ROOT/'act'/'lantern28.npz'","ROOT/'lantern28.npz'"))
        patch('rotations28.py',source('rotations28'))
        v=code('tides27.py')
        key="    if not hasattr(e,'coral27'):e.coral27=Passage(e,encode(e.k,o),spec[3])"
        assert v.count(key)==1
        v=v.replace(key,"""    if not hasattr(e,'coral27'):
        z=encode(e.k,o)
        e.coral27=Passage(e,z,spec[3])
        if m in """+repr(tuple(cfg['lantern']))+""":
            from pilot28 import Navigator
            e.coral27.actor=Navigator(e.k,z,e.role)""")
        patch('tides27.py',v)
        v=code('coral27.py')
        key='    y=values(a.k,x,h,wts,method)'
        assert v.count(key)==1
        v=v.replace(key,'''    if len(x)==768:
        from pilot28 import values as projected
        y=projected(a.k,x,h,wts,method)
    else:
    '''+key)
        patch('coral27.py',v)
    return files,edits
def publish(tag,cfg=None,seal=True):
    old=s.collect
    s.collect=protocol
    try:
        s.freeze(tag,cfg,seal)
        if seal:
            row=record(tag);row['publish28']=sha(__file__)
            save(packed(tag).parent/'package.json',row)
    finally:s.collect=old
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('tag');q.add_argument('--preview',action='store_true')
    v=q.parse_args()
    publish(v.tag,seal=not v.preview)
