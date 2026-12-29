"""Ablation with the existing contingency branch and only the response tables."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'supper'/'agent'))
import tureen24 as frozen
def respond(e,o,old,prior,prob,normal,book,mode):
    u=normal(e,o,old,prior,prob)
    v=frozen.choose(e,o,u)
    if u!=v:e.mark24='adapted'
    return v
