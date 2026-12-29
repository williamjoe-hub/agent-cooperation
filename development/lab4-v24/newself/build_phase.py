"""Rebuild phase24 replacements from a clean V22-S source directory."""
from pathlib import Path
import sys
D = Path(__file__).resolve().parent
BASE = D.parent / "base"
OUT = D / "phase"

def make(base=BASE, out=OUT):
    out.mkdir(exist_ok=True)
    for index, name in enumerate(('joint11','work_self','replan14','branch15','transfer8')):
        src=(base/(name+'.py')).read_text(encoding='utf8')
        if name=='transfer8':
            sig='def graph(k, cap, relay):\n'
            fn='from phase24 import transfer\n    return transfer(k, cap, relay)'
            end=src.index('def proposal(',src.index(sig))
        else:
            sig='def graph(k,mode,cap):\n'
            fn=f'from phase24 import finish\n    return finish(k, {index}, mode, cap)'
            end=src.index('def propose(',src.index(sig))
        first=src.index(sig)+len(sig)
        src=src[:first]+'    '+fn+'\n\n\n'+src[end:]
        if name=='joint11':
            start=src.index('            picks=[]')
            stop=src.index('    stored=items',start)
            src=src[:start]+'''            left, right = best_contact(k, s, a), best_contact(k, t, b)
            if not left and not right:
                return
            score, c, allowed = max(left, right)

'''+src[stop:]
            where=src.index('def edges(k,z,mode):')
            src=src[:where]+'''@lru_cache(2048)
def best_contact(k, pos, item):
    if item == 1:
        return ()
    dest = k.goals if item == 9 else k.pots
    best = ()
    for score, c, allowed in options(k):
        if item not in allowed:
            continue
        d = k.dist[c][pos]
        gain = max(k.dist[g][pos] - d - k.link[c,g] for g in dest)
        if gain >= -1:
            best = max(best, (gain - .09*d + .04*score, c, allowed))
    return best


'''+src[where:]
        if name=='work_self':
            src=src.replace('@lru_cache(32768)\ndef paths(k,s,h,timers,c):', '''def paths(k,s,h,timers,c):
    return uncrowded(k,s,h,timers)


@lru_cache(32768)
def uncrowded(k,s,h,timers):''')
        (out/(name+'.py')).write_text(src,encoding='utf8',newline='\n')
    (out/'phase24.py').write_bytes((D/'phase_template.py').read_bytes())
if __name__=='__main__':
    make(*map(Path,sys.argv[1:]))

