"""Independent stress panel, sampling dead-end station geometry before any scores."""
from validation26 import *
COUNT=8
NAMES=('coach','coach2','blind3')

def select():
    keys=[]
    for j in range(508,997,4):
        k=core.kitchen(make(j,1)[0][0])
        if critical(k):
            keys.append(j)
            if len(keys)==COUNT:break
    assert keys
    p=D/'audit'/'probes26.json'
    spec=dict(ids=keys,seeds=[seed(j)for j in keys],partners=list(NAMES))
    if p.exists():assert json.loads(p.read_bytes())==spec
    else:p.write_text(json.dumps(spec,indent=1),encoding='utf8')
    purge()
    return keys

def inventory():
    print(audit_zip(),guard.mem(),flush=True)
    t=time.perf_counter()
    agent=submission.Agent(BASE)
    for j in select():
        for key in NAMES:
            run(agent,j,partner(j,key),1,CONTROL)
        purge()
        print('STRESS',j,'ready',round(time.perf_counter()-t,1),guard.mem(),flush=True)

if __name__=='__main__':
    inventory()

