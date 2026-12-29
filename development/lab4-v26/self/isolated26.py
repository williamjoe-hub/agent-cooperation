"""Check that an isolated role with no shared planning caches reproduces all recorded actions."""
from finalpairs26 import *
def test(j,role):
    power(4200)
    if j in (495,450):where=WORK/'hotfinal'
    elif 600<=j<620:where=WORK/'multifinal'
    else:where=WORK/'fresh26'
    row=json.loads((where/f'{j}.json').read_text())
    with np.load(where/f'{j}.npz')as d:A=d['a']
    assert hashlib.sha256(A.tobytes()).hexdigest()==row['base']['digest']
    seeds=row['seeds'];spec=generate(row['f'],row['m'])
    obs=[initial(spec,s)for s in seeds]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0]);states=[encode(k,o)for o in obs]
    agent=submission.Agent(artifact)
    agent.reset([29010000+i+role for i in range(16)],role)
    ts=[];score=[0]*16
    for t,actions in enumerate(A.tolist()):
        if t:obs=[decode(k,z,t)for z in states]
        c=time.process_time();a=agent.act_batch(obs);ts.append(time.process_time()-c)
        for i,(x,y)in enumerate(map(lambda v:divmod(v,6),actions)):
            assert a[i]==(x,y)[role],(j,role,t,i,a[i],x,y)
            states[i],r=step(k,states[i],x,y);score[i]+=r
    assert score==row['base']['score']
    result=dict(j=j,role=role,peak=max(ts),total=sum(ts),mem=mem()[-1],episodes=len(score),steps=len(A))
    print('isolated',result,flush=True)
    path=WORK/'isolated26.json'
    cache=json.loads(path.read_text())if path.is_file()else {}
    cache.setdefault(str(j),{})[str(role)]=result
    path.write_text(json.dumps(cache,indent=1))
if __name__=='__main__':test(int(sys.argv[1]),int(sys.argv[2]))
