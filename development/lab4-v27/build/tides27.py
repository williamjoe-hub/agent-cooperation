"""Choose a generalist only when both observed action likelihoods and job timing support it."""
from coral27 import Trial,Track,Transit,Coast,encode,critical,family
WAVES={
  1:('violet',1440,1,8),2:('saddle',2880,1,8),3:('boreal',2880,1,8)
}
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
    spec=config[m]
    if not hasattr(e,'coral27'):e.coral27=Passage(e,encode(e.k,o),spec[3])
    return e.coral27.act(e,o,old,spec)
def trial(e,o,old,etc):
    fm=family(e.k)
    if fm not in WAVES:return old(e,o)
    v=int(etc[0]);s=WAVES[fm]
    spec=(etc[1],int(etc[2]),int(etc[3]),v)if len(etc)>1 else (*s[:3],v)
    return play(e,o,old,{fm:spec})

