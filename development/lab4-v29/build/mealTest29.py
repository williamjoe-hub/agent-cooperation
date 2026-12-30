import lastmeal29
def install(submission,args):
    mode=int(args[0])
    old=submission.Episode.act
    submission.Episode.act=lambda e,o:lastmeal29.respond(e,o,old,mode)

