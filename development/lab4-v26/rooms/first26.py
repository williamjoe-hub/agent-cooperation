from probeall26 import *
cohorts=dict(**probe26.getfamilies(9),bc=bcset,core=list(RULES))
def rows():
    for kind,actors in cohorts.items():
        for n in actors:
            p=path('base',9,n,'dev')
            if p.exists():
                a=get('base',9,n,'dev')
                yield kind,n,a
if __name__=='__main__':
    t=int(sys.argv[1]) if len(sys.argv)>1 else 24
    print('kind base move stay true interact own-hit onchange onion fed pot station east west center mode')
    for k in cohorts:
        a=np.concatenate([v[:,:t]for kind,n,v in rows()if kind==k])
        m=a[:,:,1]//4
        y=m%9
        print(k,len(a),np.round([(a[:,:,15]==0).sum(1).mean(),(a[:,:,7]==4).sum(1).mean(),(a[:,:,7]==5).sum(1).mean(),a[:,:,12].sum(1).mean(),(a[:,:,3]!=a[:,:,9]).sum(1).mean(),(a[:,:,3]==3).sum(1).mean(),((a[:,:,3]==3)&(a[:,:,9]==1)).sum(1).mean(),np.isin(m,[31,33,15]).sum(1).mean(),np.isin(m,[10,52,16]).sum(1).mean(),(y>=5).sum(1).mean(),(y<=2).sum(1).mean(),(y==4).sum(1).mean()],2))

