"""Ablation of the early graph on all independent connected layouts."""
from ablate26 import *
def complete():
    with np.load(BASE/'model.npz')as f:base=dict(f)
    src=WORK/'ablation26.json'
    dst=WORK/'ablation-all26.json'
    data=json.loads(dst.read_text())if dst.is_file()else json.loads(src.read_text())
    for fn in sorted((WORK/'fresh26').glob('*.json')):
        j=int(fn.stem)
        if j%5==4 or str(j)in data:continue
        row=json.loads(fn.read_text())
        clear();power(4200)
        rec=overlay2.run_one(j,base,selfanchor26)
        delta=[x-y for x,y in zip(row['base']['score'],rec['score'])]
        data[str(j)]=dict(early=delta,late=rec['delta'],extra=rec['cpu'],actual=row['delta'])
        dst.write_text(json.dumps(data))
    assert len(data)==80
    early=sum(sum(v['early'])for v in data.values())
    late=sum(sum(v['late'])for v in data.values())
    actual=sum(sum(v['actual'])for v in data.values())
    worse=sum(sum(x<0 for x in v['early'])for v in data.values())
    print('ablation',len(data),early,late,actual,'negative',worse)
    assert early+late==actual
if __name__=='__main__':complete()

