from probe26 import *
import probe26
probe26.getfamilies=lambda m:dict(warm=trainlist[:7],example=trainlist[18:],pg=trainlist[7:12],raw=trainlist[12:18],aurora=warmset[:8],mosaic=warmset[8:16],garden=warmset[16:],mate0=indset[:5],mate1=indset[5:])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('net')
    p.add_argument('--epoch',type=int,nargs='+')
    p.add_argument('--step',type=int,default=200);p.add_argument('--flag',type=int,nargs='+',default=[1]);p.add_argument('--t',type=int,nargs='+',default=[14,32])
    p.add_argument('--group');p.add_argument('--save',action='store_true')
    cfg=p.parse_args();guard(4200)
    epochs=cfg.epoch or sorted(int(p.stem[3:])for p in (ACT/cfg.net).glob('net*.npz')if int(p.stem[3:])%cfg.step==0)
    o=Roller(9,cfg.model,cfg.group)
    z=o.test(cfg.net,epochs[-1],400)
    assert np.array_equal(z[:,0],o.base)
    o.show(z,'base')
    print('base score by group',{k:round(float(o.base[v].mean()),3)for k,v in o.spans.items()},flush=True)
    for e in epochs:
        for t in cfg.t:
            for f in cfg.flag:
                z=o.test(cfg.net,e,t,config=f)
                o.show(z,(cfg.net,e,t,f))
                print('actual',{k:round(float(z[v,0].mean()),3)for k,v in o.spans.items()},flush=True)
                if cfg.save:
                    out=W/'fork';out.mkdir(exist_ok=True)
                    np.savez_compressed(out/f'{cfg.net}_{e}_{t}_{f}.npz',summary=z,names=o.names,base=o.base,labels=o.group)

