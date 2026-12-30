"""Fast paired simulator screening on development layouts, separate from the locked suites."""
from junctionscore30 import *
import navgrid30 as gates
import worldscore29 as proc
def prep(r,style,dll):
    m,spec,k,partners,hz,ids,u=proc.data('dev',r);n=len(hz)
    k,board,g=layout(spec)
    names=['w-'+q.stem[3:]for q in partners]
    ref=np.array([read(WORK/'studies/dev/islet'/f'{r}-{key}.json')['orders']for key in names]).ravel()
    assert dll.prepare24(1,k.w,len(board),board.ctypes.data,None,0)==2
    dll.setup25()
    w=tr.joined(tr.pad(f,len(board))for f in partners);dll.bank24(len(partners),w.ctypes.data)
    op=(hz[:,:,18]==0).argmax(1)+1;op[hz[:,-1,18]==1]=400
    b=hz[:,:,10].sum(1)
    if style<0:style=[1,13,13,6][r%5]
    if style==0:ids[:,2]=op
    else:ids[:,2]=gates.activation(r,k,style,names)
    assert np.all(ids[:,2]>=op)
    return g,ids,u,hz,b,ref
def compare(cfg):
    dst=HOME/'studies'/cfg.path;dst.mkdir(exist_ok=True,parents=True)
    dll=host()
    data={}
    for tag in cfg.tags:
        archive=HOME/'nets'/tag
        steps=read(archive/'current.json')['checkpoints']
        for step,stamp in steps.items():
            if cfg.ticks and int(step)not in cfg.ticks:continue
            f=archive/f'net{step}.npz';assert sha(f)==stamp
            data[tag+step]=(stamp,model_read(f))
    series=collections.defaultdict(list)
    for r in (cfg.maps or list(range(40)))[cfg.offset::cfg.stride]:
        fam=[4,2,1,0,3][r%5]
        if fam not in cfg.families:continue
        difs=[];begin=time.perf_counter()
        for style in cfg.style:
            vals=None
            for tag,(stamp,p) in data.items():
                path=dst/f'{r}-{tag}-{style}-{cfg.mix}.npz'
                if not path.is_file():
                    if vals is None:
                        budget(cfg.guard);vals=prep(r,style,dll)
                    g,ids,u,hz,b,ref=vals
                    n=len(b);out=np.empty((n,6),'i2')
                    rc=dll.replay30(g.ctypes.data,n,ids.ctypes.data,u.ctypes.data,hz.ctypes.data,p.ctypes.data,out.ctypes.data,-1,cfg.mix,None)
                    assert 0<=rc<max(9,n*.30),(r,rc)
                    np.savez_compressed(path,stamp=stamp,res=out,ref=ref,base=b,ids=ids)
                else:
                    with np.load(path)as info:
                        assert stamp==str(info['stamp'])
                        out=info['res'];ref=info['ref'];b=info['base'];ids=info['ids']
                y=out[:,0];dif=int(np.sum(y-ref))
                difs.append((dif,tag,style))
                series[fam,tag,style].append([dif,len(b),int((ids[:,2]<400).sum()),int((y==0).sum()-(ref==0).sum()),float(np.mean(out[:,1])),int((y-b).sum())])
        print('layout',r,'top',max(difs),'secs',round(time.perf_counter()-begin,2),flush=True)
    for key,rows in series.items():
        sums=np.sum(rows,axis=0)
        print(*key,'gain %+d / %d active %d zero %+d jam %.1f gale %+d'%(sums[0],sums[1],sums[2],sums[3],sums[4]/len(rows),sums[5]),'maps',[q[0]for q in rows])
if __name__=='__main__':
    import collections
    ar=argparse.ArgumentParser();ar.add_argument('tags',nargs='+')
    ar.add_argument('--path',default='junctiongrid')
    for name,default in dict(style=[-1],families=[4,2],maps=None,ticks=None).items():ar.add_argument('--'+name,nargs='+',type=int,default=default)
    for name,d in dict(mix=1,offset=0,stride=1,guard=2260).items():ar.add_argument('--'+name,type=int,default=d)
    compare(ar.parse_args())
