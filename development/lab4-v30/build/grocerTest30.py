def install(submission,args):
    import grocer30
    old=submission.Team.pair
    name,mode=args
    def route(self,o):
        return grocer30.enhance(self,o,old(self,o),name,int(mode))
    submission.Team.pair=route

