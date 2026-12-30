def install(sub,args):
    import festival30
    old=sub.Episode.act
    def act(e,o):
        return festival30.act(e,o,old,{i:int(args[0])for i in range(4)})
    sub.Episode.act=act

