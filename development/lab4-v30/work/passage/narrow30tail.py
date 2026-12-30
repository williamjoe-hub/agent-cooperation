"""Feedback with end-of-game order count as the objective, accepting only replicated directions."""
from narrow30select import *
TERMS={
 'all':'1.0,0.002,0,252,394,9',
 'tight':'1.55,0.001,0,252,394,9',
 'either':'0.9,0.001,1,252,394,8',
 'order':'1.1,0.001,2,252,394,8',
 'vote':'1.2,0.001,3,252,394,9',
 'hold':'1.0,0.001,7,252,394,9',
 'pass':'0.55,0.001,11,252,394,7',
 'quick':'0.85,0.001,1,296,394,8',
 'only':'1.2,0.001,1,321,394,8',
 'soon':'1.15,0.001,1,252,307,8',
 'alone':'1.2,0.001,1,252,394,160',
 'move':'1.1,0.001,17,252,394,8',
 'food':'1.0,0.001,33,252,394,6',
 'short':'1.3,0.001,65,252,394,6',
 'avoid':'1.15,0.001,129,252,394,6',
}
def makeend(raw,name,debug=False):
    spec=TERMS.get(name,name).split(',')
    z,p=float(spec[0]),float(spec[1])
    mask,lo,hi,gap=map(int,spec[2:])
    keys,x,samples=raw
    n,pairs=x.shape[:2];ix=np.arange(n);base=(keys>>34).astype('i')-1
    v=x[:,:,:,3]
    delta=v-v[ix,:,base][:,:,None]
    valid=(x[:,:,:,8]==400).all(axis=1)
    role=x[ix,:,base,11]
    turn=x[ix,:,base,12]
    if mask&256:delta=delta*((turn>=lo)&(turn<hi))[:,:,None]
    mean=delta.mean(1);se=delta.std(1)/math.sqrt(max(1,pairs-1))
    wins=(delta>0).sum(1);loss=(delta<0).sum(1)
    profile=np.array([int(n[3:].split('-')[0]) for n in read(HOME/'tail.json')['roster']])
    who=profile[x[ix,:,base,10].astype('i')]
    supporters=np.stack([(delta*(who[:,:,None]==j)).sum(1)for j in (118,119,120,121,131,132,133,134)])
    ok=valid&(mean>0)&(wins>loss)&(wins>=3)
    if mask&1:ok&=((supporters>0).sum(0)>=2)&((supporters>0).sum(0)>(supporters<0).sum(0))
    if mask&2:ok&=(np.minimum(delta[:,1::2].sum(1),delta[:,::2].sum(1))>0)
    if mask&4:ok&=(supporters[:4].sum(0)>0)&(supporters[4:].sum(0)>0)
    if mask&8:ok&=(((role[:,:,None]==0)*delta).sum(1)>0)&(((role[:,:,None]==1)*delta).sum(1)>0)
    if mask&16:ok[base==5,:]=False;ok[:,4:6]=False
    if mask&32:ok&=(keys[:,None]>>13&7)==1
    if mask&64:ok&=(keys[:,None]>>13&7)!=1
    if mask&128:ok&=(base[:,None]==4)
    q=mean-se*z;q[~ok]=-100;w=q.argmax(1)
    keep=q[ix,w]>p
    if debug:
        for j in sorted(ix[keep],key=lambda j:q[j,w[j]]*samples[j,0],reverse=True)[:10]:
            a=w[j];print(unpack_key(keys[j]),a,'use',samples[j,0],'w/l',wins[j,a],loss[j,a],list(map(int,supporters[:,j,a])))
    return name,(lo,hi,gap,0),(keys[keep].copy(),w[keep].astype('u1'))
def test(a):
    raw=readfull(a.tag)
    names=a.names if 'list'not in a.names else list(TERMS)
    specs=[makeend(raw,n,debug=i==0 and a.detail)for i,n in enumerate(names)]
    print('books',[(k,len(g[0]))for k,p,g in specs])
    data=training(6434781,'mixed',a.each)if a.st=='train'else validation(a.st)
    rows=evaluate(data,specs)
    dest=HOME/(a.out+'.npz')
    assert not dest.exists()
    np.savez_compressed(dest,settings=np.array([x[0]for x in rows]),delta=np.stack([x[2]for x in rows]),group=data[-1],peer=np.take(data[0],data[2][:,1]),role=data[2][:,0])
    save(dest.with_suffix('.json'),dict(tag=a.tag,pool=a.st,opts=names,sha=sha(dest),inputs=memo([HOME/(a.tag+'.npz'),BUILD/'narrows29Policy.py',Path(__file__)])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('st');p.add_argument('out');p.add_argument('names',nargs='+')
    p.add_argument('--each',type=int,default=6);p.add_argument('--detail',action='store_true')
    test(p.parse_args())
