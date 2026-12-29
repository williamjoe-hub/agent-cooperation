import sys,pickle,zlib
from pathlib import Path
D=Path(__file__).resolve().parent
def look(j,who,n,variant,ix,first,last,skip=0):
    p=D/'data'/f'{j}-{who}-{n}-{variant}-0.dat'
    d=pickle.loads(zlib.decompress(p.read_bytes()))
    i=ix//n
    m=d['map']
    print('       '+' '.join(str(x) for x in range(len(m['grid'][0]))))
    for y,r in enumerate(m['grid']):print(f'{y:>5}  '+' '.join('·'if c==' 'else c for c in r))
    w=len(m['grid'][0])
    def pose(x):return f'{x//4%w}{x//4//w}'+str('^v><'[x%4])
    def hand(h):return {3:'O',5:'B',9:'S',1:'-'}[h]
    tr=d['traces'][ix]
    for t in range(first,last):
        z=tr[t];q=tr[max(0,t-1)]
        if skip<0 and t%skip:continue
        if skip and t%skip!=0 and z[2:4]==q[2:4]:continue
        print(f'{t:3} {pose(z[i])}{hand(z[i+2])} {pose(z[1-i])}{hand(z[3-i])} {z[4][0]:2}/{z[4][1]:2} {"^v><.!"[z[6]]}{"^v><.!"[z[7]]} {"*" if z[10]!=q[10]else ""}',','.join(str(y%w)+str(y//w)+hand(h) for y,h in z[5]))
if __name__=='__main__':look(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],*map(int,sys.argv[5:]))

