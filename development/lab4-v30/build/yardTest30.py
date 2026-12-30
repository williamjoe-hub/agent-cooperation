def install(submission,args):
    import slope25,yards30
    before=slope25.Team.pair
    mode=int(args[0])
    def pair(self,obs):
        return yards30.enhance(self,obs,before(self,obs),mode)
    slope25.Team.pair=pair
