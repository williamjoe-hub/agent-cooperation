from setup26 import *
from record26 import scene,generate
import overlay2, selfanchor26
from core import choose
def family(j):
    row=json.loads((WORK/'v25gold'/f'{j}.json').read_text())
    f,m,ss=scene(j)
    spec=generate(f,m)
    k=kitchen(initial(spec,ss[0]))
    row['new']=row['base']
    with np.load(WORK/'v25gold'/f'{j}.npz')as data:a=data['a']
    return k,row,spec,a
overlay2.family=family
def study():
    with np.load(BASE/'model.npz')as f:base=dict(f)
    dst=WORK/'ablation26.json'
    data=json.loads(dst.read_text())if dst.is_file()else {}
    for fn in sorted((WORK/'fresh26').glob('*.json')):
        j=int(fn.stem)
        if j%5==4 or str(j)in data:continue
        row=json.loads(fn.read_text())
        if min(row['change'])>=400 and not any(row['delta']):continue
        clear();power(4400)
        rec=overlay2.run_one(j,base,selfanchor26)
        delta=[x-y for x,y in zip(row['base']['score'],rec['score'])]
        print(j,'early benefit',sum(delta),'worst',min(delta),'memory',mem(),flush=True)
        data[str(j)]=dict(early=delta,late=rec['delta'],extra=rec['cpu'],actual=row['delta'])
        dst.write_text(json.dumps(data))
if __name__=='__main__':study()


