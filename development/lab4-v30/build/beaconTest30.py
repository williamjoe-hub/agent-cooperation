from setup30 import *
from functools import lru_cache
def install(sub,args):
    import platformTest29,journey29,waytest29,beacon30,joint29
    @lru_cache(6)
    def custom(tag):
        key=tag.rstrip('0123456789')
        i=tag[len(key):]
        path=HOME/'nets'/key/f'net{i}.npz'
        assert sha(path)==read(path.parent/'current.json')['checkpoints'][i]
        return journey29.load(path)
    joint29.Planner=beacon30.Beacon
    joint29.values=beacon30.values
    waytest29.weights=custom
    platformTest29.install(sub,args)
