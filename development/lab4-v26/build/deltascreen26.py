"""Evaluate a scenario set in a single pass. The published agent has no simulator dependency."""
import rundock26 as fp
from lab25 import *
if __name__=='__main__':
    from types import SimpleNamespace
    for tag in sys.argv[1:]:
        epochs=[h for h in [400,800,1200,1600,2000,2400,2800,3200,3600,3800]if (D/'act'/tag/f'net{h}.npz').is_file()]
        spec=SimpleNamespace(guard=4520,study='delta26',tag=tag,gate=64,method='delta',epochs=epochs,modes=[3,5,7,9,11],flags=[1],first=64,last=96)
        fp.evaluate(spec)
        fp.summary(spec.study,spec.tag,spec.gate)

