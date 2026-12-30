def install(submission,args):
    import sys,os
    sys.path.insert(0,os.path.dirname(submission.__file__))
    import echo30
    style,delay,side=map(int,args)
    before=submission.Episode.act
    assert not hasattr(submission.Episode,'testingEcho')
    def new(e,o):
        if not e.k.bridge or len(e.k.pots)!=2 or not e.k.feed:return before(e,o)
        a=echo30.play(e,o,before,style,delay,side)
        w=getattr(e,'remedy30',None)
        if w is not None and w.total:e.debug26={'repair':w.total,'supply':int(w.supply)}
        return a
    submission.Episode.testingEcho=True
    submission.Episode.act=new
