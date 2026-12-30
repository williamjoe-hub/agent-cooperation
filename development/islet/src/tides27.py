"""Choose a generalist only when both observed action likelihoods and job timing support it."""
from coral27 import Trial,Track,Transit,Coast,encode,critical,family
class Passage(Trial):
    def willing(self,k,i,z,t,m,root):
        if self.mode<8:return super().willing(k,i,z,t,m,root)
        w=self.w;v=self.mode
        if t<21 or w.strong(6) or min(w.bad)<max(4,.158*t):return False
        r,b,l=self.guess.posterior(k,z,i,t,w,root/'coast26_class.npz')
        if r>.075:return False
        if v==8:return l>(.86 if m==3 and critical(k)else .73)
        if v==9:return l>.84 and (m!=3 or not critical(k))
        if v==10:return l>.59 and (m!=3 or not critical(k))
        if v==11:return l>.78 and (w.dry>=16 or w.jams>.14*t or w.nochange>=12)
        if v==12:return l>.88 and w.dry<32 and not critical(k)
        return False
def play(e,o,old,config):
    if not e.response.unseen:return old(e,o)
    m=family(e.k)
    if m not in config:return old(e,o)
    if m==2:
        from paths27 import skew,costs
        if skew(e.k) and min(a[1] for a in costs(e.k)[3])<8:return old(e,o)
    spec=config[m]
    if not hasattr(e,'coral27'):
        z=encode(e.k,o)
        e.coral27=Passage(e,z,spec[3])
        if m in (3,):
            from pilot28 import Navigator
            e.coral27.actor=Navigator(e.k,z,e.role)
    return e.coral27.act(e,o,old,spec)
