"""A reproducible branch of the frozen submission. Only files needed at inference are included."""
from series27 import *
import weave27,series27
ROOT28=ROOT.parent/'lab4-v28'
CASES={}
BAY={1:('violet',1440,1,8),2:('saddle',2880,1,8),3:('boreal',2880,1,8)}
DELTA={**IRIS,'gates':{**IRIS['gates'],6:3},'pan':{1:(10,2),2:(17,2),8:(12,2)},'bridge':{2:('pebble',2880,0)},'bridge_version':4,'coral':BAY,'tides':True,'safer':True}
CASES['delta']=DELTA
def collect28(cfg):
    files,edits=weave(cfg)
    def patch(n,b):
        if isinstance(b,str):b=b.encode('utf-8')
        edits[n]=digest(b);files[n]=b
    def readcode(n):return files[n].decode('utf8')
    entry=readcode('submission.py');layernumber=0
    def layer(s):
        nonlocal entry,layernumber
        ident=f'before28_{layernumber}';layernumber+=1
        key='    def act(self, obs):'
        assert entry.count(key)==1
        entry=entry.replace(key,key+'\n'+s.replace('PREV','Episode.'+ident)+'\n        return self.'+ident+'(obs)\n\n    def '+ident+'(self, obs):')
    if cfg.get('safer'):
        # A single unexplained move is weak evidence against a stochastic scripted teammate.
        v=readcode('permit27.py')
        s='    if r>.24:return False'
        assert s in v
        patch('permit27.py',v.replace(s,s+'\n    if m==6 and (strong or bad<max(3,.122*t)):return False'))
    if cfg.get('tides'):
        s=source('tides27')
        s=re.sub(r'WAVES=\{.*?\}\n','',s,flags=re.S)
        patch('tides27.py',s)
        key='return coral27.play(self, obs,'
        assert key in entry
        entry=entry.replace(key,'import tides27\n            return tides27.play(self, obs,')
    if cfg.get('pan'):
        plan=cfg['pan'];assert cfg.get('bridge')
        pan=source('pantry27').replace("ROOT/'rail'/name/('m%d.npz'%m)","ROOT/('turn28_%s_%d.npz'%(name,m))")
        patch('pantry27.py',pan)
        for m,(delay,mode) in plan.items():
            base='candle'if m==1 else 'supply'
            for name in ([base]if mode==0 else [base+'B']if mode==1 else [base,base+'B']):
                path=D27/'rail'/name/f'm{m}.npz'
                assert read(path.with_suffix('.json'))['digest']==sha(path)
                patch(f'turn28_{name}_{m}.npz',path.read_bytes())
        s=source('courier28').split('\ndef combined(')[0]+'\n'
        s=re.sub('(?m)^PAN=.*$',lambda _:'PAN='+repr(plan),s)
        patch('courier28.py',s)
        q=readcode('bridgegate27.py')
        assert 'e.crossing27=Divider(e,encode(e.k,o))'in q
        q=q.replace('e.crossing27=Divider(e,encode(e.k,o))',"\n        from courier28 import Exchange\n        e.crossing27=Exchange(e,encode(e.k,o))")
        patch('bridgegate27.py',q)
        layer('        if self.surface24 in '+repr(tuple(plan))+':\n            import courier28\n            return courier28.choice(self, obs, PREV, *courier28.PAN[self.surface24])')
    patch('submission.py',entry)
    return files,edits
def bake(name,cfg=None,seal=True):
    cfg=cfg or CASES[name]
    prev=series27.weave;old=weave27.weave
    series27.weave=weave27.weave=collect28
    try:
        process(name,cfg,stage=seal,ref='iris')
        if seal:
            row=record(name)
            row['compiler28']=sha(__file__)
            save(packed(name).parent/'package.json',row)
    finally:
        series27.weave=prev;weave27.weave=old
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('tag');args.add_argument('--preview',action='store_true');v=args.parse_args()
    bake(v.tag,seal=not v.preview)

