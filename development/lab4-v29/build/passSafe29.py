"""Support reuse from several dev populations in the same Python process."""
import passTest29
def install(submission,args):
    ep=submission.Episode
    if hasattr(ep,'real29'):ep.act=ep.real29
    else:ep.real29=ep.act
    passTest29.install(submission,args)

