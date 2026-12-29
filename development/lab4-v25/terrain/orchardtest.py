from bench import *
from orchard import pick
def ids():
    keep=[]
    for j in range(300,500):
        if pick(core.kitchen(initial(map_for(j),21000322))):keep.append(j)
        if j%10==9:purge()
    return keep
def main(index,models,n):
    agent=submission.Agent(BASE)
    path=D/'rings25.json'
    if path.is_file():picks=json.loads(path.read_text())
    else:
        picks=ids()
        path.write_text(json.dumps(picks))
    selected=ranges(index)
    print('count',len(picks),'using',selected,flush=True)
    assert max(selected)<len(picks)
    for p in selected:
        j=picks[p]
        who=DEV[p%len(DEV)] if p<12 else VAL[(p-12)%len(VAL)]
        purge()
        for v in models.split(','):
            d=run(agent,j,who,n,v)
            print(p,j,who,v,d['scores'],[tr[-1][-1]for tr in d['traces']],round(d['decision'],2),round(d['peak'],3),guard.mem(),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],int(sys.argv[3])if len(sys.argv)>3 else 2)

