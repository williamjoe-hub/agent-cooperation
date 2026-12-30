from pathlib import Path
def install(submission,args):
    import sys
    sys.path.insert(0,str(Path(submission.__file__).parent))
    import tidepath30 as route,conductor29
    folder=Path(__file__).resolve().parents[1]/'search'
    route.table=lambda tag,m:folder/tag/f'm{m}.npz'
    settings={}
    for p in args:
        m,key,delay,style=p.split('_')
        settings[int(m)]=(key,int(delay),int(style))
    original=submission.Episode.default29
    def run(e,o):
        if e.surface24 in settings:
            return route.action(e,o,submission.Episode.route29,settings[e.surface24])
        return original(e,o)
    submission.Episode.default29=run
