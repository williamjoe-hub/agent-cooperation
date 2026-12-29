"""Combine the validated motion predictor, room assistant, exchange and ring policies."""
from ship26 import *
import argparse
DISPATCH='''            if self.response.unseen and not self.k.bridge:
                import connected26
                import breakwater26
                from work13 import area
                where = area(self.k)
                if where == 2 or where == 3 and connected26.critical(self.k):
                    if not self.active:
                        return connected26.choose(self, obs, own_prior26)
                elif where in (0, 1, 3):
                    return breakwater26.act(self, obs, Episode.prior25 if self.active else own_prior26,
                        lambda name: root / ("coast26_" + name + ".npz"))
                elif not self.active:
                    return own_prior26(self, obs)
            return self.prior25(obs)
        if self.surface24 == 9:
            import clockwork26
            return clockwork26.control(self, obs, Episode.prior25,
                lambda name: root / ("clock26_" + name + ".npz"), 1)
'''
def generate(key):
    s=(D/'bloom26.py').read_text()
    s=s[:s.index('LOOKUP=')]+'''LOOKUP={1:('saucer2000',1),3:('tart1600',0),5:('fountain1200',1),6:('clover2000',1),7:('arcade1600',1)}

def forecast(m,a,w,p,t,v,stall):
    if m not in LOOKUP or t<15 or min(w.bad)<max(3,.14*t) or w.strong(7):return
    rule,bc,warm,pg,cold=map(float,p)
    if pg>.205 or rule>.23 or cold>.32:return
    if warm+bc<.60 and not (warm>.38 and stall):return
    other,student,trained=a.reader.posterior(a.k,w.old,a.i,t,w,a.weights('coast'))
    if m==1 and (warm<.71 or trained<.86 or t<21):return
    if t<=82 and (trained>.87 or trained>.46 and warm>.64) and student<.45:return LOOKUP[m]

''' +s[s.index('def expert('):]
    s=s.split('\ndef trial(')[0].rstrip()+'\n'
    (D/f'{key}.py').write_text(s)
def build(tag,code='beacon26',roomnet='station800',coast='breakwater26',additions=None,which=1):
    start=ENTRY.index('            if self.response.unseen and not self.active')
    entry=ENTRY[:start]+DISPATCH+ENTRY[ENTRY.index('        import march26'):]
    entry=entry.replace('name + ".npz"), 1)','name + ".npz"), '+str(which)+')')
    def include(add,script,net,get,adjust,content):
        for key in ('clockwork26','look26','waves26','mimic26','roam26'):script(key)
        script(coast,'breakwater26.py')
        if which==1:
            text=get('clockwork26.py')
            text=text[:text.index('    def choose(')]+text[text.index('    def select('):]
            text=text[:text.index("        if name=='tonic'")]+text[text.index('\ndef control('):]
            adjust('clockwork26.py',text)
        net(roomnet,'clock26_station.npz')
        for t in (2240,3360,4150):net(f'straitplus{t}',f'coast26_{t}.npz')
        add(D/'clues/moves.npz','coast26_moves.npz')
        add(D/'clues/coast64.npz','coast26_class.npz')
        entry_text=get('submission.py')
        a=entry_text.index('        import march26')
        b=entry_text.index('    def prior25',a)
        first=entry_text[a:b].replace('lambda name: root / ("fit25_" + name + ".npz")',
            'lambda name: root / ({"moves": "coast26_moves.npz", "coast": "coast26_class.npz"}.get(name, "fit25_" + name + ".npz"))')
        adjust('submission.py',entry_text[:a]+first+entry_text[b:])
        if additions:additions(add,script,net,get,adjust,content)
    stage(tag,public_code=code,entry=entry,extra=include)
if __name__=='__main__':
    generate('beacon26')
    build('beacon')

