"""Test the exact exported module without touching the original Agent or its ZIP."""
def install(submission,args):
    import narrow30
    if args:
        narrow30.TABLE=args[0]
        narrow30.policy.cache_clear()
    old=submission.Episode.act
    submission.Episode.act=lambda e,o:narrow30.act(e,o,old)
