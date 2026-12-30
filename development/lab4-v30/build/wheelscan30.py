"""Native, role-paired development probe for public ring layouts. Excludes all locked cases."""
from wheelscore30 import *
from cover29 import peers28
from collections import defaultdict
def cohort(m,pool,groups,after,mode):
    spec=public()[m];k,objects,g=layout(spec)
    h=host()
    assert h.prepare24(1,k.w,len(objects),objects.ctypes.data,None,0)==2
    h.setup25()
    paths=[];ids=[];traces=[];draws=[];scores=[];labels=[]
    for f in sorted((HOME/'studies'/pool/'dory').glob(f'{m}-*.json')):
        r=read(f)
        if r['group']not in groups:continue
        peer=peers28.file(m,r['name'])
        assert r['cfg']['peer']==sha(peer)
        with np.load(f.with_suffix('.npz'))as z:history=z['tr']
        for i,batch in enumerate(history):
            for j,w in enumerate(batch):
                accept=np.isin(w[:,19],[17,31]if mode==1 else [17,31,14])
                t=np.flatnonzero(accept & (w[:,18]==0) & (np.arange(400)>=after)&(np.arange(400)<=108))
                cut=int(t[0])if len(t)else 400
                ids.append((i,len(paths),cut))
                traces.append(w);labels.append(r['group'])
                draws.append(np.random.default_rng(r['seeds'][j]+2-i).random(400))
                scores.append(r['orders'][i][j])
        paths.append(peer)
    assert paths
    bank=tr.joined(tr.pad(f,len(objects)) for f in paths);h.bank24(len(paths),bank.ctypes.data)
    return g,np.array(ids,'i2'),np.array(traces,'i2'),np.array(draws,'f'),np.array(scores,'i'),np.array(labels),h
def run(a):
    budget(a.guard)
    root=HOME/'nets'/a.model
    items=read(root/'current.json')['checkpoints']
    for m in a.maps:
        g,ids,hz,noise,scores,labels,h=cohort(m,a.pool,a.groups,a.after,a.mode)
        n=len(scores);out=np.zeros((n,6),'i2')
        print('map',m,'n',n,'base',round(scores.mean(),4),'start',sum(ids[:,2]<400),flush=True)
        for tick,check in items.items():
            if a.ticks and int(tick)not in a.ticks:continue
            path=root/f'net{tick}.npz'
            assert sha(path)==check
            w=model_read(path)
            for mix in a.mix:
                result=h.replay30(g.ctypes.data,n,ids.ctypes.data,noise.ctypes.data,hz.ctypes.data,w.ctypes.data,out.ctypes.data,-1,mix,None)
                assert 0<=result<max(14,len(scores)//4),(m,tick,result)
                gain=out[:,0]-scores
                print(m,a.model+tick,mix,'total %+d'%gain.sum(),'zero %+d'%((out[:,0]==0).sum()-(scores==0).sum()),
                      'replay',result,'roles',*[gain[ids[:,0]==i].sum()for i in (0,1)],'groups',*[key+'%+d'%gain[labels==key].sum()for key in a.groups],
                      'jam',round(out[:,1].mean(),2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('--ticks',type=int,nargs='+');p.add_argument('--maps',nargs='+',type=int,default=[1,4,6])
    p.add_argument('--groups',nargs='+',default=['ppo','mid']);p.add_argument('--pool',default='chalk')
    p.add_argument('--mix',nargs='+',type=int,default=[1]);p.add_argument('--after',type=int,default=14);p.add_argument('--mode',type=int,default=1)
    p.add_argument('--guard',type=int,default=2800)
    run(p.parse_args())

