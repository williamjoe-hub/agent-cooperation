"""Restore the archived training states without using validation partners."""
from lab20 import *
import shutil
def restore():
    source=P19/'build/corpus'
    if not list(source.glob('*.bin')):
        assert len(list((D/'corpus').glob('*.bin')))>=250
        return
    (D/'corpus').mkdir(exist_ok=True)
    for p in source.iterdir():
        if p.suffix in ('.bin','.json'):
            shutil.copyfile(p,D/'corpus'/p.name)
if __name__=='__main__':restore()
