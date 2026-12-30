from common29 import *
import adapter28
def install(submission,args):
    rewrite={}
    table={}
    for option in args:
        a,k,p,v=option.split('_')
        m=int(a)
        rewrite[m]=(k,float(p),int(v))
        table[m]=BUILD/'rail'/k/f'm{m}.npz'
        assert table[m].is_file()
    if not hasattr(adapter28,'oldfetch'):adapter28.oldfetch=adapter28.fetch
    adapter28.CONFIG.update(rewrite)
    def fetch(k,z,i,file,h):
        m=int(file.stem.split('_')[-1])
        return adapter28.oldfetch(k,z,i,table.get(m,file),h)
    adapter28.fetch=fetch
