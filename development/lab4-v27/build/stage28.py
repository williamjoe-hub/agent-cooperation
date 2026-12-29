"""Insert the selected response controller and frozen option policies into a reproducible submission."""
import bundle28 as b
from bundle28 import *
from io import BytesIO

SWITCH={1:('shade',.54,64),6:('score',.54,1),7:('crest',.40,2)}
SILK={**DELTA,'reply':SWITCH}
CASES['silk']=SILK
def collect(cfg):
    files,edits=collect28(cfg)
    def patch(n,s):
        payload=s.encode('utf8')if isinstance(s,str)else s
        files[n]=payload;edits[n]=digest(payload)
    def code(n):return files[n].decode('utf8')
    if cfg.get('reply'):
        pick=cfg['reply']
        patch('adapter28.py',source('adapter28').replace('CONFIG={}','CONFIG='+repr(pick)))
        for m,(name,th,fl)in pick.items():
            p=D27/'rail'/name/f'm{m}.npz'
            assert sha(p)==read(p.with_suffix('.json'))['digest']
            with np.load(p,allow_pickle=False)as z:
                k=z['keys'];a=z['actions'];good=z['count']>=(fl>>8)+1
                if fl&2:good&=(k<np.uint64(121<<54))
                data=BytesIO()
                np.savez_compressed(data,keys=k[good],actions=a[good]);patch(f'stochastic28_{name}_{m}.npz',data.getvalue())
        q=code('router27.py')
        key='                            self.promoted=True'
        assert q.count(key)==1
        q=q.replace(key,key+'\n                            from adapter28 import accept\n                            self.use_reply=accept(m,s)')
        key='            act=choose(self.new if self.promoted else self.actor,z,t,self.model,self.shake)'
        assert q.count(key)==1
        q=q.replace(key,'''            act=None
            if self.promoted and self.use_reply:
                from adapter28 import suggest
                act=suggest(self.new,z,t,m)
            if act is None:
    '''+key)
        patch('router27.py',q)
    return files,edits
def freeze(tag,cfg=None,seal=True):
    old=b.collect28
    b.collect28=collect
    try:
        b.bake(tag,cfg,seal)
        if seal:
            row=record(tag)
            row['stage28']=sha(__file__)
            save(packed(tag).parent/'package.json',row)
    finally:b.collect28=old
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('tag');q.add_argument('--preview',action='store_true')
    v=q.parse_args()
    freeze(v.tag,seal=not v.preview)
