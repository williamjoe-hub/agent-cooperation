from probe24 import *
def check(g,m,n):
    for job in jobs(g,m,n):
        data=cached(*job,None,True)
        k=kitchen(initial(data['map'],0))
        rec=[]
        for r,log in zip(data['runs'],data['traces']):
            if r['left']:continue
            s=Style(SIGNAL)
            i=r['role']
            prob=[];zold=None
            for t,z in enumerate(log[:91]):
                q=tuple(z[:4])+(tuple(z[4]),tuple(map(tuple,z[5])))
                s.update(k,q,i);s.sent(z[6+i])
                if t in (5,10,15,20,30,45,60,90):prob.append(sum(s.prob[:3]))
            rec.append(prob)
        print(m,job[1],(100*np.mean(rec,axis=0)).astype('i').tolist())
if __name__=='__main__':
    for m in ['2','8']:
        for g in ('rules','dev','val','cold'):check(g,m,4)
