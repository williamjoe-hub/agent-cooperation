"""Build the observer and paired-PPO experiment on the exact base architecture."""
from setup30 import *
def make(name,src,rules):
    t=(D/src).read_text(encoding='utf8')
    for a,b in rules:
        assert a in t,a
        t=t.replace(a,b)
    (P/name).write_text(t,encoding='utf8')
if __name__=='__main__':
    make('oar30.hpp','eager29.hpp',[
        ('constexpr int NX29=NIN+224;', '#include "belief30.inc"\nconstexpr int NX29=NIN+352;'),
        ('struct Profile29:Seer {','struct Profile29:Seer {\n    Belief30 belief;'),
        ('Seer::note(x,z,i,a,t);','Seer::note(x,z,i,a,t);belief.learn(x,z,i,t);'),
        ('extend29(z,i,t,x,h,n);assert','extend29(z,i,t,x,h,n);n=belief.extend(z,i,t,x,n);assert')])
    make('oartrain30.py','anticipate29.py',[
        ('from common29 import *','from setup30 import *'),
        ('def get_net(p,m):',"""def proxies(m):
    return ['live0-0','live2-32','live5-64','live4-96','live6-128','mix131-48','mix132-208','mix133-576','mix134-1024','pg24_7']
def allowed(m,name):
    return not any((R27/'studies'/a/'base'/f'{m}-{name}.json').exists() for a in ('chalk','burn','stove'))
def get_net(p,m):"""),
        ('width(m)+224','width(m)+352'),
        ("path=BUILD/('eagerroom29.dll' if m==9 else 'eagerhall29.dll')","path=P/('oarroom30.dll' if m==9 else 'oarhall30.dll')"),
        ('tr.setup(dll,m,actors)','tr.setup(dll,m,list(actors)+proxies(m))'),
        ("where=BUILD/'nets'/cfg.name","where=HOME/'nets'/cfg.name"),
        ("actors=pool(m,cfg.group)","""ref=proxies(m)
    assert len(ref)==10 and all(allowed(m,n) and locate(m,n).exists() for n in ref)
    actors=[n for n in pool(m,cfg.group) if allowed(m,n) and n not in ref]"""),
        ("BUILD/'eager29.hpp',BUILD/'skills29.py'","P/'oar30.hpp',P/'belief30.inc',P/'mkbelief30.py',BUILD/'eager29.hpp'"),
        ("BUILD/('eagerroom29.dll' if m==9 else 'eagerhall29.dll')","P/('oarroom30.dll' if m==9 else 'oarhall30.dll')"),
        ("info=dict(config=vars(cfg),roster=actors","info=dict(config=vars(cfg),proxies={n:sha(locate(m,n))for n in ref},roster=actors"),
        ('if j==0:adjust[:-224]*=cfg.adapt','if j==0:adjust[:-128]*=cfg.adapt'),
        ('if step%20==0:budget()','if step%20==0:budget(3010)')])

