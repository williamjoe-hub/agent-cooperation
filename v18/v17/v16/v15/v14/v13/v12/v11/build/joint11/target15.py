from probe import *
import subprocess,random
from concurrent.futures import ThreadPoolExecutor
V=R/'v10/v9/v8/v7' if (R/'v10').is_dir() else R.parent/'lab4-v7'
X=D/('reach.exe'if os.name=='nt'else 'reach')
def compile_search():
    s=(V/'build/self7/flows.cpp').read_text()
    s=s.replace('if(index7!=7||c!=49)on.push_back(s);','on.push_back(s);')
    s=s.replace('if(m.val<quota)for(int t:ps[4])add(t);','''int onions=3*m.val,plates=m.val;
  for(int j=0;j<2;j++){
   onions+=min(3,23-z.p[j])+(z.h[j]==3)+3*(z.h[j]==9);
   plates+=(z.h[j]==5)+(z.h[j]==9);
  }
  for(int c:ctrs){onions+=(itemAt(z,c)==1);plates+=(itemAt(z,c)==2);}
  if(onions<3*quota)for(int t:ps[4])add(t);''')
    s=s.replace('if(min(z.p[0],z.p[1])<=21||index7==8||index7==2)','if(plates<quota&&min(z.p[0],z.p[1])<=21)')
    s=s.replace('if(z.p[potAt(mate[t])]>20)add(t);','if(z.p[potAt(mate[t])]>20 || (z.p[potAt(mate[t])]<=6&&h2==5))add(t);')
    s=s.replace('if(h==5&&z.p[potAt(mate[u])]<=20)x[k++]={s,4};','if((h==3&&h2==5) || h==5&&z.p[potAt(mate[u])]<=20)x[k++]={s,4};')
    s=s.replace('ret-=(c/W-3)*1.5f;', 'ret-=(c/W-3)*.7f;')
    s=s.replace('return ret;', '''int p=z.p[1];
 if(p<=20)ret+=linker*.4f;
 if(time>366 && p>20)ret-=linker*.4f*(23-p);
 return ret;''')
    s=s.replace('int best=0,who=0,finish=0;', '''int pref;cin>>pref;
 for(int j=0;j<pref;j++){
   int pair;cin>>pair;
   State&z=B[0].z;int a=pair/6,b=pair%6;
   if(a==5){B[0].val+=z.h[0]==9;apply(z,0);}
   if(b==5){B[0].val+=z.h[1]==9;apply(z,1);}
   z.s[0]=nxt[z.s[0]][a];z.s[1]=nxt[z.s[1]][b];
   for(auto&p:z.p)if(p<=20&&p)p--;
 }
 int best=0,who=0,finish=0;''')
    (D/'reach.cpp').write_text(s)
    subprocess.run(['g++','-std=c++17','-O3','-I'+str(V/'v6/src'),str(D/'reach.cpp'),'-o',str(X)],check=True)

def job(args):
    n,width=args
    m=json.loads((R/'public-maps.json').read_bytes())[7]
    k,_,_=start(m,1,33)
    rng=random.Random(157387+n)
    p=[16.163,13.731,.161,5.187,10.31,6.883,6.372,11.54,3.756,.634,3.668,1.131,.000723]
    p=[v*rng.uniform(.88,1.12)for v in p]
    p[8]=rng.uniform(-1,5)
    s=(79,rng.choice([43,83,187,41]))
    if n%2:s=s[::-1]
    prefix=[]
    if n>=100:
        with np.load(R/'base/skills.npz') as data:
            idx=int(data['orders7'][:,13].argmin())
            s=tuple(data['poses7'][idx].tolist())
            prefix=data['move7'][idx,:(120+((n-100)%15)*14)].tolist()
    payload=f"{k.w} {len(m['grid'])}\n"+'\n'.join(l.replace(' ','.')for l in m['grid'])+f"\n{width} {440-len(prefix)} {n} {s[0]} {s[1]} 7 15 {rng.randrange(100)}\n"+' '.join(map(str,p))+'\n'+str(len(prefix))+' '+' '.join(map(str,prefix))+'\n'
    begin=time.perf_counter()
    o=subprocess.check_output([X],input=payload.encode()).decode().split()
    if len(o)<2 or o[1]=='-':return None
    o[1]=''.join(str(x//6)+str(x%6) for x in prefix)+o[1]
    z=(*s,1,1,(23,23),())
    times=[]
    for t,(a,b) in enumerate(zip(o[1][0::2],o[1][1::2]),1):
        z,d=step(k,z,int(a),int(b))
        times.extend([t]*d)
    print(n,s,len(times),times[-4:],round(time.perf_counter()-begin,1),flush=True)
    return dict(n=n,start=s,width=width,params=p,times=times,path=o[1])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--compile',action='store_true')
    p.add_argument('--width',type=int,default=9800)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--n',type=int,default=21)
    c=p.parse_args()
    if c.compile:compile_search()
    with ThreadPoolExecutor(3) as pool:rows=list(pool.map(job,[(i+c.offset,c.width)for i in range(c.n)]))
    save('reach%d.json'%c.offset,[r for r in rows if r])
