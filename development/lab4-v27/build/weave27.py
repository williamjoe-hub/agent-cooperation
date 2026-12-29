"""Assemble the frozen V26 base and selected V27 development treatments."""
from ship27 import *
import ship27
BASELINE={1:('cable',3600,0),3:('citrus',2025,0),4:('angle',3375,0),5:('wok',3150,0),6:('river',2700,0),7:('solace',3600,1),9:('copper',3630,1)}
COOK={3:('duo',10),4:('choir',10),7:('main',10)}
DEV={'mint':dict(routing=2,paths=2,clear=1,policies=BASELINE,lunch=COOK,rescue={6:0,7:2},chain=22)}
original=ship27.collect
def weave(cfg):
    files,changes=original(cfg)
    def patch(name,s):
        b=s.encode('utf8')if isinstance(s,str)else s
        changes[name]=digest(b)
        files[name]=b
    def get(n):return files[n].decode('utf8')
    def rail(m,name):
        p=D27/'rail'/name/('m%d.npz'%m)
        j=read(p.with_suffix('.json'));assert j['digest']==sha(p)
        patch(f'turn27_{name}_{m}.npz',p.read_bytes())
    def install_script(n):patch(n+'.py',source(n))
    def layer(s):
        nonlocal entry,k
        ident=f'next27_{k}';k+=1
        key='    def act(self, obs):'
        assert entry.count(key)==1
        entry=entry.replace(key,key+'\n'+s.replace('PREV','Episode.'+ident)+'\n        return self.'+ident+'(obs)\n\n    def '+ident+'(self, obs):')
    entry=get('submission.py');k=0
    if cfg.get('lens'):
        ids=list(cfg['lens']);q=source('lens27')
        q=q.replace("ROOT/'act'/('forecast%d.npz'%m)","ROOT/('forecast27_%d.npz'%m)")
        patch('lens27.py',q)
        for m in ids:
            p=D27/'act'/f'forecast{m}.npz';assert read(p.with_suffix('.json'))['sha']==sha(p)
            patch(f'forecast27_{m}.npz',p.read_bytes())
        q=get('router27.py')
        marker='self.new=(Studio if e.surface24==9 else Flow)(e.k,z,e.role)'
        assert marker in q
        q=q.replace(marker,'from lens27 import Tower,Orbit\n        if e.surface24 in '+repr(tuple(ids))+':self.new=(Tower if e.surface24==9 else Orbit)(e.k,z,e.role,e.surface24)\n        else:'+marker)
        patch('router27.py',q)
    if cfg.get('gates'):
        q=get('router27.py')
        install_script('permit27')
        q=q.replace('class Course(Read):','from permit27 import gate\nMODES='+repr(cfg['gates'])+'\n\nclass Course(Read):')
        for a,b in [
            ('if version==0 or (not strong','if (m in MODES and not self.closed and t>=21) or version==0 or (not strong'),
            ('if eligible(m,t,q,s,bad,strong,version):','if (gate(m,t,q,s,bad,strong,MODES[m]) if m in MODES else eligible(m,t,q,s,bad,strong,version)):'),
            ('(21 if version==0 else 52)','(82 if m in MODES else 21 if version==0 else 52)')]:
            assert q.count(a)==1,a
            q=q.replace(a,b)
        patch('router27.py',q)
    if cfg.get('coral'):
        for name in ['symmetry27','transit27','rescue27','clear27']:
            if name+'.py'not in files:install_script(name)
        q=source('coral27')
        q=q.replace("ROOT/'act'/name/('net%d.npz'%epoch)","ROOT/('coral27_%s%d.npz'%(name,epoch))")
        q=re.sub('(?m)^CONFIG=.*$',lambda _:'CONFIG='+repr(cfg['coral']),q)
        patch('coral27.py',q)
        for name,epoch,_,_ in cfg['coral'].values():
            sub=D27/'act'/name
            assert sha(sub/f'net{epoch}.npz')==read(sub/'current.json')['checkpoints'][str(epoch)]
            patch(f'coral27_{name}{epoch}.npz',(sub/f'net{epoch}.npz').read_bytes())
        layer('        if self.surface24 is None and self.response.unseen and not self.k.bridge:\n            import coral27\n            return coral27.play(self, obs, PREV, coral27.CONFIG)')
    if cfg.get('chain'):
        install_script('chain27')
        layer("""        if self.surface24 is None and self.response.unseen and self.k.bridge and self.k.onions and self.k.plates:
            import chain27
            return chain27.choose(self, obs, PREV, """+str(cfg['chain'])+')')
    if cfg.get('lunch'):
        rules=cfg['lunch']
        s=source('lunch27')
        s=re.sub('(?m)^CONFIG=.*$',lambda _:'CONFIG='+repr(rules),s)
        s=s.replace("ROOT/'rail'/name/('m%d.npz'%m)","ROOT/('turn27_%s_%d.npz'%(name,m))")
        for m,(name,_) in rules.items():
            nr=['leftA','leftB','rightA','rightB']if name=='duo'else ['broth']if name in('delivery','main')else ['stew0','stew1','stew2'] if name=='choir'else [name]
            for n in nr:rail(m,n)
        patch('lunch27.py',s)
        layer('        if self.surface24 in '+repr(tuple(rules))+':\n            import lunch27\n            return lunch27.play(self, obs, PREV)')
    if cfg.get('rescue'):
        rescue=cfg['rescue']
        install_script('rescue27')
        if 'clear27.py'not in files:install_script('clear27')
        layer('        if self.surface24 in '+repr(tuple(rescue))+':\n            import rescue27\n            return rescue27.play(self, obs, PREV, '+repr(rescue)+'[self.surface24])')
    patch('submission.py',entry)
    return files,changes
def build(tag,cfg=None,extract=False):
    ship27.collect=weave
    try:
        info=stage(tag,cfg or DEV[tag],False)
        info['compiler']=sha(__file__)
        save(packed(tag).parent/'package.json',info)
    finally:ship27.collect=original
    if extract:
        from unpack27 import expand
        expand(tag)
    return info
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag')
    p.add_argument('--extract',action='store_true');p.add_argument('--promote',action='store_true')
    a=p.parse_args()
    if a.promote:promote(a.tag)
    else:build(a.tag,extract=a.extract)

