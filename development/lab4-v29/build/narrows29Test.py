"""Install an inference module in a fresh Gale or V29 development process."""
from common29 import *
import narrows29
def install(submission,args):
    narrows29.ROOT=BUILD/'narrows29'
    settings=[]
    for row in args:
        tag,*values=row.split('_')
        if not values:
            spec=read(narrows29.ROOT/('narrows29_'+tag+'.json'))['settings']
            values=list(map(int,spec))
        settings.append((tag,*map(int,values)))
    narrows29.SETTINGS=tuple(settings)
    old=submission.Episode.act
    submission.Episode.act=lambda e,o:narrows29.respond(e,o,old)if e.surface24==7 else old(e,o)
