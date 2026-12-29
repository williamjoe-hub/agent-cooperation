"""Fit a compact shelf policy on earlier development maps and V26 current data."""
from probe26 import *
from collections import defaultdict
def family(j):
    if j<50:return readj(j)
    t=j-50;assert 0<=t<50
    meta=json.loads((OLD/'chef25_dev.json').read_text())
    row=meta['cases'][str(t)]
    spec=generator()(row['f'],row['m']);k=kitchen(initial(spec,row['seeds'][0]))
    assert 22000000<=row['m']<22100000
    with np.load(OLD/f'slope25/{t}.npz')as z:a=z['a']
    score=[]
    for raw,path in zip(row['initial'],a.T.tolist()):
        state=tuplez(raw);count=0
        for ab in path:
            state,r=step(k,state,*divmod(ab,6));count+=r
        score.append(count)
    row['new']={'score':score}
    return k,row,spec,a
OPTIONS={
 'reach':( ('reacho','reachs','reachp','ooss','opp','oops','oss','chaintray','chainplate','multi1','multi2'),(2,1,22,0,2),4,900000),
 'one':( ('reacho','reachs','reachp','ooss','opp','oops','oss','chaintray','chainplate','multi1','multi2'),(2,1,23,0,1),60,660000),
 'one2':( ('reacho','reachs','reachp','ooss','opp','oops','oss','chaintray','chainplate','multi1','multi2'),(2,2,23,0,1),60,660000),
 'both':( ('reacho','reachs','reachp','ooss','opp','oops','oss','chaintray','chainplate','multi1','multi2'),(2,2,23,0,2),3,750000),
 'all':( ('reacho','reachs','reachp','ooss','opp','oops','oss','chaintray','chainplate','multi1','multi2'),(3,2,23,0,3),60,1750000),
 'fast':( ('reacho','reachs','reachp','ooss','opp','oops','oss','chaintray','chainplate','multi1','multi2'),(1,1,21,0,2),2,600000),
 'direct':( ('reacho','reachs','reachp','ooss','opp','oops','oss'),(2,1,23,0,2),60,1300000),
 'budget':( ('reacho','reachs','reachp','ooss','opp','oops','oss'),(2,2,23,0,2),60,1300000)
}
def thin(start,stop,method,ids=None,mode=0):
    dst=WORK/(method+str(start)+'thin.json')
    data=json.loads(dst.read_text())if dst.exists()else {}
    names,cfg,gap,cap=OPTIONS[method]
    for j in ids or range(start,stop):
        if j%5==4:continue
        power()
        k,row,spec,a=family(j)
        for s,name in lines(k).items():
            if name not in names:continue
            key=f'{j}_{name}'
            if key in data:continue
            r=test(j,name,s,k,row,a,cfg,cap,gap,(0,8,12,20,27,36,40,44,48,52,56,60,65,72,84))
            data[key]=r;dst.write_text(json.dumps(data))
        print('done',j,row['f'],method,flush=True)
if __name__=='__main__':
    a,b,method,*ids=sys.argv[1:]
    for m in method.split(','):
        thin(int(a),int(b),m,list(map(int,ids)))


