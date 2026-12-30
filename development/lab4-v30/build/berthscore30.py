from berthfit30 import *
def show(pool,side,p,details=True):
    idx=np.flatnonzero(pool.active & (pool.side==side))
    if not len(idx):return 0,0,0,[]
    y=pool.test(idx,p)[:,0];base=pool.ref[idx];diff=y-base
    z=(y==0).sum()-(base==0).sum()
    grp={str(label):int(diff[pool.group[idx]==label].sum())for label in sorted(set(pool.group[idx]))}
    return len(idx),int(diff.sum()),int(z),grp
def main(a):
    budget(a.guard)
    mode,delay=map(int,a.keys[0].split('_'))
    env=Pool(a.m,mode,delay,False)
    print('games',len(env.meta),'base',round(float(env.ref.mean()),3),'zeros',int((env.ref==0).sum()),flush=True)
    for k in a.keys:
        env.trigger(*map(int,k.split('_')))
        env.cache()
        for tag in a.names:
            root=HOME/'nets'/tag
            info=read(root/'current.json')
            values=info['checkpoints']
            for t,d in values.items():
                if int(t) not in a.ticks and (a.ticks or t!=list(values)[-1]):continue
                f=root/f'net{t}.npz';assert sha(f)==d
                with np.load(f) as p:theta=p['params']
                s=info['params']['side']
                print(a.m,k,tag,t,s,*show(env,s,theta),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('m',type=int);a.add_argument('names',nargs='+');a.add_argument('--ticks',nargs='*',type=int,default=[])
    a.add_argument('--keys',nargs='+',default=['1_36','2_44','3_44']);a.add_argument('--guard',type=int,default=2400)
    main(a.parse_args())

