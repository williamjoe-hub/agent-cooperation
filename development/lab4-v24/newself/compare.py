from firstbench import *
import firstbench,fast24b,random,inspect
def pair(m,models):
    logs={}
    reference=None
    for name,mod in models:
        firstbench.fast24=mod or fast24
        if mod and hasattr(mod,'clear'):mod.clear()
        plans,cost=run(m,mod is not None,False)
        if reference is None:reference=plans
        assert plans==reference,m
        logs[name]=cost
    return logs
if __name__=='__main__':
    models=[('base',None)]
    k=sys.argv.index('--')
    models.extend((name,__import__(name))for name in sys.argv[1:k])
    data={}
    for j,i in enumerate(sys.argv[k+1:]):
        while avail()<1150:time.sleep(6)
        data[int(i)]=pair(int(i),models[j%len(models):]+models[:j%len(models)])
        (D/('cmp_'+'_'.join(sys.argv[1:k])+'.json')).write_text(json.dumps(data))
        print('match',i,{n:(round(stats[1],4),round(stats[2],4))for n,stats in data[int(i)].items()})
    totals={n:np.sum([v[n]for v in data.values()],axis=0)for n,m in models}
    for name,arr in totals.items():print('TOTAL',name,np.round(arr,4).tolist())

