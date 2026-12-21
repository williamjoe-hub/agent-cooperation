from inspect12 import *
def new_entries(idx,name):
    k,z,times,mv=next(skills(idx));m=maps[idx];g=initial(m,0)['objects']
    key=P(name).stem.removeprefix('out')
    raw=(D/name).read_text().splitlines()[-1] if (D/name).exists() else json.loads((D/'runs12.json').read_bytes())[key]['final']
    n,t,p,q,path=raw.split()
    a=tuple(tuple(map(int,path[2*i:2*i+2]))for i in range(len(path)//2))
    z=(int(p),int(q),*z[2:]); poses=[];moves=[];orders=[]
    for start,actions in [(z,a),((z[1],z[0],*z[2:]),tuple((j,i)for i,j in a))]:
        ss,tt=trace(k,start,actions)
        if len(tt)<int(n):continue
        assert tt[-1]==int(t)
        poses.append(start[:2]);moves.append([6*i+j for i,j in actions]);orders.append(tt)
    return g,poses,moves,orders
if __name__=='__main__':
    arrays={}
    for i,(idx,name) in enumerate([(6,'win6.dat')]):
        g,p,a,t=new_entries(idx,name)
        for n,v in [('board',g),('poses',p),('move',a),('orders',t)]:arrays[n+str(i)]=np.array(v,dtype='i2')
    np.savez(D/'bonus12.npz',**arrays)


