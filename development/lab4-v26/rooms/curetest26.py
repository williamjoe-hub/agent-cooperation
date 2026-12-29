from probeall26 import *
def test(net,epoch,t,flags):
    g='pg,aurora,mosaic,garden'
    roller=Roller(9,'cure26',g)
    native=roller.test(net,epoch,t,1)
    r=roller
    print('base',net,t,round(native[:,0].mean(),3),round((native[:,0]-r.base).mean(),3),int((native[:,0]==0).sum()),flush=True)
    for f in flags:
        if available()<4200:guard(4200)
        v=r.test(net,epoch,t,f);a=v[:,0];delta=a-native[:,0]
        print(net,t,f,'delta',round(delta.mean(),4),'zero',int((a==0).sum()),'loss',int((delta<0).sum()),'win',int((delta>0).sum()),'gain',np.round([delta[x].mean()for x in r.spans.values()],3),flush=True)
if __name__=='__main__':
    guard(4200)
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('epoch',type=int)
    p.add_argument('--at',type=int,nargs='+',default=[30])
    p.add_argument('--flag',nargs='+',type=int,default=[121,122,123,126,127,128,129,241,242,244,245,246,247,249,631,632,633,634,721,722,729,911,912,914,917,919,1231,1232,1233,2431,2433,2437])
    a=p.parse_args()
    for t in a.at:test(a.name,a.epoch,t,a.flag)
