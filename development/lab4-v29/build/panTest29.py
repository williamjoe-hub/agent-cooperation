import launch29,launchtest29,pantry29
def install(submission,args):
    launch29.Hall=pantry29.Pantry
    pantry29.MODES[4]=int(args[0])
    launchtest29.install(submission,args[1:])

