"""Interpretable thresholds for early support, persistent obstruction and inert teammate fallback."""
LABELS=('any','dense','sure','poor','inactive','lack','since','skill','guard','late','later','late55',
        'hand','stuck','rescue','freedom','plain','raw','lateraw','last','hard','cold','uncertain',
        'strict','patience','bridge','t0','t1','t2','t3','t4','t5','t6','t7','t8','t9')
class Trigger:
    def __init__(self):
        self.cool=0;self.votes=0;self.faith=0;self.dry=0
    def options(self,data):
        if data is None:return ()
        t,gate,level,scratch,p,q,vote,warm,fit,fed,held,sold,cups,since,drought,hand,still,age,sales,err,prob,gap=data
        if t<21:return ()
        if gate or scratch or vote>120 or q>240:self.cool=24
        else:self.cool=max(0,self.cool-1)
        raw=level>=2 and p>600
        if self.cool or gate:self.votes=0;return ()
        self.votes=max(0,min(96,self.votes+(2 if raw else -1)))
        near=level>=1 or err>.25*t and (p>=300 or prob>530)
        innocent=fed+held+sold==0
        low=fed<=max(1,t//71) and not held and not sold
        dense=raw and err>.34*t and (p>820 or fit<-1150)
        sure=raw and self.votes>=16 and p>810 and err>.21*t and (warm>fit-120 or fit<-1130 or prob>790)
        weak=raw and t>=29 and p>840 and err>.34*t and prob>800
        specific=raw and t>=29 and p>970 and err>.37*t and prob>950
        strict=raw and t>=28 and fit<-1190 and p>850 and err>.26*t and prob>700
        inactive=err>.3*t and t>=35 and innocent and still>=4
        idle=raw and innocent and t>=45
        behind=age>=79 and t>=82 and (sales+1)*76<t
        short=t>=92 and sales*83+90<t
        jam=hand>=26 or drought>=38 or age>=91
        pause=hand>=43 or drought>=58 or age>=114
        urgent=hand>=53 or drought>=68 or age>=123
        stress=hand>=38 and still>=5 or drought>=64 or hand>=51
        danger=hand>=63 or drought>=76 or age>=131
        lock=hand>=76 or drought>=91 or age>=152
        neutral=hand>=56 or drought>=72
        tests=(raw,dense,sure,weak,raw and inactive,raw and idle,raw and short,
               raw and (jam or low and t>=45),raw and (behind or pause),raw and pause,raw and danger,raw and urgent,
               raw and hand>=38,raw and stress,near and danger,near and pause,
               neutral,raw and (jam or low and t>=26),near and (neutral or age>=127),lock,
               specific,strict,near and (urgent or raw and jam),raw and err>.39*t and t>=28 and p>=930,
               near and lock,near and stress,
               dense or near and danger,specific or near and danger,weak or near and danger,
               strict or near and urgent,raw and innocent and t>=25 or near and danger,
               raw and low and t>=31 or near and danger,sure and low or near and danger,
               specific and low or near and pause,raw and pause or lock,dense and low or near and urgent)
        assert len(tests)==len(LABELS)
        return tuple(name for name,ok in zip(LABELS,tests)if ok)

