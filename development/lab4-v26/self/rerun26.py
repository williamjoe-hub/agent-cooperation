"""Repeat worst timing deltas with fresh processes on the same pinned thread."""
from multipairs26 import *
def repeat(j):
    power(4100);pin()
    old,new=('v25gold','fresh26')if j<600 else('multiold','multifinal')
    version='old'if artifact==BASE else 'new'
    row,_=paired(j,submission.Agent(artifact),WORK/old)
    ref=json.loads((WORK/(old if version=='old' else new)/f'{j}.json').read_text())['base']
    assert ref['digest']==row['base']['digest']
    assert ref['score']==row['base']['score']
    path=WORK/'rerun26.json'
    data=json.loads(path.read_text())if path.is_file()else {}
    data.setdefault(str(j),{})[version]=row['base']
    path.write_text(json.dumps(data,indent=1))
if __name__=='__main__':repeat(int(sys.argv[1]))
