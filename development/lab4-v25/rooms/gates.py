"""Threshold alternatives for selecting a learned-actor response from visible evidence."""
def strength(r,option=0):
    t,loss,drought,delay,same,frozen,clash,quiet,fed,cups,held,sold,takes,since,static,pg,rules,fit,warm,margin,wp,sp=r
    if t<14:return 0
    err=loss/max(1,t);pg*=.001;rules*=.001;fit*=.001;warm*=.001;margin*=.001;wp*=.001;sp*=.001
    if rules>.57 or err<.115:return 0
    supported=wp+sp
    plausible=pg>.73 or fit<-1.1 or warm>fit-.23
    low=(not fed and not held)or t>=65 and fed+held<=t/54
    sterile=(low and since>=32 or t>=71 and fed<2 and not sold)
    if margin>.13 and not fed and not held and not cups:return 0
    if option==0:
        if t>=21 and (err>.19 and supported>.8 and plausible or err>.45 and fit<-1):return 2
    elif option==1:
        if t>=21 and (err>.3 and supported>.8 and plausible or err>.39 and fit<-1.0):return 2
    elif option==2:
        if t>=21 and err>.28 and (fit<-1.04 or wp+sp>.88 and pg>.78):return 2
        if t>=43 and err>.18 and low and fit<-.68:return 1
    elif option==3:
        if err>.26 and (fit<-1.05 or wp+sp>.75 and pg>.72):return 2
        if t>=40 and err>.16 and low and fit<-.56:return 1
    elif option==4:
        if err>.33 and fit<-.95 or fit<-.83 and err>.25 and supported>.88:return 2
        if t>=37 and err>.22 and sterile and fit<-.55:return 1
    elif option==5:
        if err>.32 and fit<-1.11 or fit<-.88 and err>.26 and supported>.9:return 2
        if t>=50 and err>.25 and sterile and fit<-.65:return 1
    elif option==6:
        if t>=21 and (err>.34 and fit<-1.1 or pg>.88 and fit<-.9 and supported>.8):return 2
        if t>=40 and sterile and err>.2 and (fit<-.75 or supported>.77):return 1
    elif option==7:
        if t>=21 and (err>.25 and fit<-.93 or pg>.87 and fit<-.71 and supported>.75):return 2
        if t>=43 and low and err>.22 and fit<-.62:return 1
    elif option==8:
        if t>=21 and (err>.26 and fit<-1.01 or pg>.88 and err>.31 and supported>.85):return 2
        if t>=52 and sterile and err>.21 and fit<-.75:return 1
    elif option==9:
        if t>=17 and fit<-.94 and err>.25 and low:return 2
        if t>=33 and fit<-.96 and err>.23:return 2
        if t>=55 and fit<-.81 and err>.25 and (sterile or pg>.77):return 1
    return 0
class Decision:
    def __init__(self,option=8):self.option=option;self.count=0
    def open(self,line,t):
        return strength(line[9],self.option)>0

def summaries(groups):
    from drive import SETS,source,np
    for group in groups:
        records=[]
        by=[]
        for name in SETS.get(group,(group,)):
            data,trs=source(name)
            row=[]
            for tr in trs:
                values=[]
                samples=[(t,v)for t,v in enumerate(tr)if v[9]is not None and (t<72 or t<188 and t%4==0 or t%8==0)]
                for opt in range(10):
                    d=Decision(opt)
                    tick=next((t for t,v in samples if d.open(v,t)),400)
                    values.append(tick)
                row.append(values)
            records+=row;by.append(np.array(row))
        x=np.array(records)
        print(group,len(x),'activated',(x<400).sum(0).tolist(),'mean',np.rint(x.mean(0)).astype(int).tolist(),'early',(x<40).sum(0).tolist(),'mid',(x<90).sum(0).tolist(),flush=True)
        if group in('bc','rules','recruit','bonus','comet'):
            for name,y in zip(SETS[group],by):print(name,(y<400).sum(0).tolist(),np.rint(y.mean(0)).astype(int).tolist())
if __name__=='__main__':
    import sys
    summaries(sys.argv[1:])

