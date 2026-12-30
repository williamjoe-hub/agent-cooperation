from setup30 import *
from functools import lru_cache
def install(sub,args):
    import canalPlayer30 as player
    @lru_cache(8)
    def path(name,m):
        f=P/'canal'/name/f'm{m}.npz'
        assert read(f.with_suffix('.json'))['digest']==sha(f)
        return f
    player.file=path
    opts={}
    for a in args:
        m,tag,*values=a.split('_')
        opts[int(m)]=(tag,*map(int,values))
        assert len(opts[int(m)])==5
    old=sub.Episode.act
    sub.Episode.act=lambda e,o:player.play(e,o,old,opts)

