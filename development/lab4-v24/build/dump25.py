from lab24 import *
import argparse
def export(tag,names):
    dest=D/'nets'/f'{tag}.npz'
    dest.parent.mkdir(exist_ok=True)
    meta={};arr={}
    for z in names:
        a=z.split(':')
        run,epoch=a[:2]
        path=D/('lattice'if len(a)>2 and a[2]=='26'else'macro')/run
        src=path/f'net{epoch}.npz'
        h=read(path/'current.json')
        assert h['models'][epoch]==sha(src)
        name=run+epoch
        meta[name]=dict(source=src.relative_to(D).as_posix(),sig=sha(src),steps=h['config']['n']*int(epoch)*400)
        with np.load(src)as w:
            for c in 'AaBbCc':arr[name+'_'+c]=w[c]
    np.savez_compressed(dest,**arr)
    save(dest.with_suffix('.json'),dict(models=meta,sha=sha(dest)))
if __name__=='__main__':export(sys.argv[1],sys.argv[2:])
