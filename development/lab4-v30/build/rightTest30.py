from setup30 import *
def install(sub,params):
    import twin30 as t
    def file(name,side):
        f=HOME/'twins'/name/f's{side}.npz'
        assert sha(f)==read(f.with_suffix('.json'))['archive']
        return f
    t.local=file
    old=sub.Episode.act
    names=params[0].split('_')
    args=tuple(map(int,params[1:]))
    def act(e,o):
        if e.surface24!=3 or o['players'][e.role]['position'][0]<=e.k.w//2:return old(e,o)
        return t.play(e,o,old,names,*args)
    sub.Episode.act=act

