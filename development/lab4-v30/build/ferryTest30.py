def install(sub,args):
    import ferry30 as f
    settings={}
    for q in args:
        m,cost,style=q.split('_')
        settings[None if m=='all' else int(m)]=(int(cost),int(style))
    old=sub.Episode.act
    sub.Episode.act=lambda e,o:f.play(e,o,old,settings)

