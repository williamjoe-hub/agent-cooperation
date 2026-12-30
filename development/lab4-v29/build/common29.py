"""One location for V29 experiments. All mutable state stays on D: in lab4-v29."""
from pathlib import Path
import sys, os, hashlib, json, time, math
BUILD=Path(__file__).resolve().parent
WORK=BUILD.parent
TOP=WORK.parent
R27=TOP/'lab4-v27'
OLDB=R27/'build'
BASE=R27/'variants'/'gale'
GALE='09165d3d766d96fce8fcf40ce76eebb603c73eee5dc4e78d77388d78d95180e4'
TEMP=WORK/'temp'
for name in "MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS OMP_NUM_THREADS BLIS_NUM_THREADS".split():
    os.environ[name]='1'
os.environ["TMP"]=os.environ["TEMP"]=str(TEMP)
sys.path.insert(0,str(OLDB))
from lab27 import read, save, sha, guard, available, public, np
D26=TOP/'lab4-v26'/'build'
def memo(file):
    return {str(f.relative_to(TOP)):sha(f) for f in file}
def inbytes(f):return hashlib.sha256(f).hexdigest()
def budget(mib=2800):
    if available()<mib:guard(mib+380)

