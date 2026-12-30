def install(submission,args):
    import pastry30
    prev=submission.Episode.__init__
    def init(e,ag,obs):
        prev(e,ag,obs)
        pastry30.select(e,obs,args[0])
    submission.Episode.__init__=init

