"""Development patch. The released agent imports Reach directly in dockplus26."""
def install(submission,args):
    import dockplus26
    from quay30 import Reach
    dockplus26.Bay=Reach

