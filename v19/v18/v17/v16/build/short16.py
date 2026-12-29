from inspect16 import *
def check(params):
    g,mode=params
    import ring16
    if mode:ring16.enable(mode)
    result=[observe(g,i,R/'src',0 if not mode else -1)[0]for i in range(2)]
    print(g,mode,np.sum(result),flush=True)
    return result
if __name__=='__main__':
    modes=list(map(int,sys.argv[2:]))
    ids=[(g,m) for m in modes for g in range(5)]
    with ProcessPoolExecutor(18,max_tasks_per_child=1) as pool:a=np.array(list(pool.map(check,ids))).reshape(len(modes),5,2,24)
    save(D/(sys.argv[1]+'.json'),dict(modes=modes,rows=a.tolist()))
    print(a.sum((2,3)),(a==0).sum((2,3)),a.sum((1,2,3)))
