"""Candidate trigger predicates evaluated on the same nominal prefixes."""
LABELS=('any','idle29','idle47','idle73','lowhelp','slide','urgent','jam','lastchance',
        'unsold','sales','under','hand22','hand38','pause68','urgent_any','deadline',
        'sure_idle','sure_low','sure_hand','sure_slide','sure_under','static','heavy_jam',
        'heavy_idle','heavy_any','rescue','support')
class Trigger:
    def __init__(self):
        self.cool=0;self.votes=0
    def options(self,data):
        if data is None:return ()
        t,gate,level,scratch,p,q,vote,warm,fit,fed,held,sold,cups,since,drought,hand,still,age,sales,err,prob,gap=data
        if t<21:return ()
        if gate or scratch or vote>120 or q>240:self.cool=24
        else:self.cool=max(0,self.cool-1)
        if self.cool or gate:return ()
        raw=level>=2 and p>600
        self.votes=max(0,min(96,self.votes+(2 if raw else -1)))
        idle=not fed and not held
        low=fed<=max(1,t//71) and not held and not sold
        jam=hand>=26 or drought>=38 or age>=91
        urgent=hand>=43 or drought>=58 or age>=114
        danger=hand>=63 or drought>=76 or age>=131
        sure=self.votes>=16 and p>810 and err>.21*t and (warm>fit-.12*1000 or fit<-1130 or prob>790)
        behind=age>=79 and t>=82 and (sales+1)*76<t
        short=t>=92 and sales*83+90<t
        active=not sold and not held and fed<=max(1,t//71)
        heavy=err>.34*t and (p>470 or fit<-1150)
        tests=(True,idle and t>=29,idle and t>=47,idle and t>=73,low and t>=32,
               jam,urgent,hand>=29 or drought>=40,danger,
               not sold and t>=87,behind,short,hand>=22,hand>=38,drought>=68,
               urgent or idle and t>=40,jam or low and t>=45 or short,sure and idle,
               sure and low,sure and hand>=24,sure and jam,sure and (behind or short),
               hand>=20 and still>=10,heavy and jam,heavy and idle,heavy,
               danger and (p>350 or prob>600),hand>=26 or low and short)
        return tuple(name for name,ok in zip(LABELS,tests) if ok and
                     (raw or name=='rescue' and level>=1 or name.startswith('heavy') and heavy))

