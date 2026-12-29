from events24 import *
def show(m,d,mode=0):
    zcount,t,a,b,path=d.split()
    k=kitchen(initial(maps[m],1))
    z=(int(a),int(b),1,1,(23,)*len(k.pots),())
    roles=[[],[]];orders=[];events=[]
    for stepid in range(int(t)):
        u,r=step(k,z,int(path[2*stepid]),int(path[2*stepid+1]))
        row=[]
        for i in range(2):
            if u[2+i]!=z[2+i]:
                s=z[i];f=s//4+(-k.w,k.w,1,-1)[s%4]
                x=('O'if f in k.onions else 'B' if f in k.plates else 'X' if f in k.goals else str(1+k.pots.index(f))if f in k.pots else chr(65+(f//k.w))+str(f%k.w))
                if f in k.pots and z[2+i]==5:x='s'+x
                if f in k.counters:x=('+'if z[2+i]>1 else '-')+x
                roles[i].append((stepid+1,x))
                row.append(f'{x:>3}@{s//4:2d}')
            else:row.append('      ')
        if u[2:4]!=z[2:4]:
            events.append((stepid+1,*row,*u[4],u[5]))
        z=u
        if r:orders.append(stepid+1)
    print('deliveries',orders)
    if mode:
        for v in events:print('%3d %6s %6s %2d %2d %s'%v)
    else:
        for r in roles:
            print(' '.join(f'{x}:{num}'for num,x in r))
if __name__=='__main__':
    pp=Path(sys.argv[1])
    show(int(pp.stem.split('_')[1]),pp.read_text().splitlines()[-1],len(sys.argv)>2)

