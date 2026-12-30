import standin29
def install(submission,args):
    ep=submission.Episode
    if not hasattr(ep,'before29stand'):ep.before29stand=ep.act
    prior=ep.before29stand
    modes={}
    for value in args:
        key,mode=value.split('_')
        for code in key.split('-'):modes[int(code)]=int(mode)
    ep.act=lambda e,o:standin29.apply(e,o,prior,modes)
