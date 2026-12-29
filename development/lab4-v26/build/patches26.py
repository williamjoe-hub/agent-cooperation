def install(tag):
    import importlib,submission
    kind,ver,*more=tag.split('+')
    mo=importlib.import_module(kind)
    old=submission.Episode.act
    submission.Episode.act=lambda e,o:mo.trial(e,o,old,int(ver),more)

