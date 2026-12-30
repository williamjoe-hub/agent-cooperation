from pathlib import Path
import sys
def install(submission,args):
    sys.path.insert(0,str(Path(submission.__file__).parent))
    import crane30
    before=submission.Episode.act
    ver=int(args[0])
    def use(e,o):return crane30.action(e,o,before,ver)
    submission.Episode.act=use
