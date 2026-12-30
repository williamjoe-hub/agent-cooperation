import offload_show as obs
from pathlib import Path
import numpy as np
obs.traces=lambda name:np.load(Path(name+'.npz'))['tr']
import sys
for x in sys.argv[1:]:
    a=x.split(',')
    obs.pretty(a[0],*map(int,a[1:]))
