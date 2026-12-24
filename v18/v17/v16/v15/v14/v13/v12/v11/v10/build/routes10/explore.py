from pathlib import Path
import json,sys,os,subprocess,random,time,argparse
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
R=D.parents[1]
V=(R/'v9/v8/v7/v6') if (R/'v9').exists() else R.parent/'lab4-v7/v6'
sys.path.insert(0,str(R/'base'))
from core import kitchen
from dynamics import step,initial
from coord import load_library,connect
import numpy as np
maps=json.loads((R/'public-maps.json').read_bytes())
exe=D/('local.exe' if os.name=='nt' else 'local')
def compile_search():
    code=(V/'src/relay.cpp').read_text()
    code=code.replace('int best=0,area','''int prefix;
 cin>>prefix;
 for(int j=0;j<prefix;j++){
    int a;cin>>a;
    beam[0].reward+=advance(beam[0].z,a/6,a%6);
 }
 int best=0,area''').replace('for(int t=0;t<horizon;t++)','for(int t=0;t<horizon && best<quota;t++)')
    code=code.replace('U key=pack(x.z)^((U)x.dest[0]<<56)^((U)x.dest[1]<<48);','U key=pack(x.z)^hash64(1+x.dest[0]*512+x.dest[1]);')
    code=code.replace('int quota=13,mode=1;', 'int quota=13,mode=2;')
    code=code.replace('float evaluate(const M& m){','''int supplies(State &z,int n){
   int count=3*n+__builtin_popcount(z.items);
   for(int i=0;i<2;i++)count+=min(3,23-z.p[i])+(z.h[i]==3)+3*(z.h[i]==9);
   return count;
 }
 float evaluate(const M& m){''')
    code=code.replace('int best=0,area','''float guide;cin>>guide;
 vector<State> ref(1,beam[0].z);vector<int> value(1,beam[0].reward);
 for(int i=0;i<horizon;i++){
   int a;cin>>a;State z=ref.back();
   value.push_back(value.back()+advance(z,a/6,a%6));ref.push_back(z);
 }
 int best=0,area''')
    code=code.replace('buf.push_back(x);','''if(guide>0){
         float diff=1e6;
         for(int j=t+1;j<=min(horizon,t+8);j+=2){
            auto& goal=ref[j];
            float delta=abs(value[j]-x.reward)*8+__builtin_popcount(goal.items^x.z.items)*1.4f;
            for(int i=0;i<2;i++){
              int s=goal.s[i]/4,r=x.z.s[i]/4;
              delta+=abs(s/W-r/W)+abs(s%W-r%W);
              if(goal.h[i]!=x.z.h[i])delta+=1.7f;
              int a=goal.p[i],b=x.z.p[i];
              delta+=1.6f*abs(max(20,a)-max(20,b))+.15f*abs(min(20,a)-min(20,b));
            }
            diff=min(diff,delta-.68f*(j-t));
         }
         x.rank-=guide*diff;
       }
       buf.push_back(x);''')
    code=code.replace('if(mode && !g && m.reward>=quota-2)', 'if(mode && !g && m.reward>=quota-2)')
    code=code.replace('for(int t:opp[4])add(t);','''int n=3*m.reward+__builtin_popcount(m.z.items);
   for(int j=0;j<2;j++)n+=min(3,23-m.z.p[j])+(m.z.h[j]==3)+3*(m.z.h[j]==9);
   if(n<3*quota)for(int t:opp[4])add(t);''')
    code=code.replace('float diff=1e6;', '''float diff=1e6;
         int count=supplies(x.z,x.reward);
         int needed=supplies(ref[t+1],value[t+1]);
         if(t+prefix>=339&&count<39)continue;
         x.rank-=max(0,needed-count)*5.f;
         if(t+prefix>289&&count<39&&x.z.s[0]/4%W>2&&x.z.s[1]/4%W>2)
            x.rank-=min(3,39-count)*7.f;
        ''')
    code=code.replace('if(t+prefix>=339&&count<39)continue;', '''if(t+prefix>=340&&count<39)continue;
         if(t+prefix>=364&&x.reward<11)continue;''')
    code=code.replace('if(itemAt(m.z,c)||mate[m.dest[1-i]]==c||', 'if(board[c]==2||')
    code=code.replace('&& !itemAt(m.z,mate[t])','')
    code=code.replace('if(h==5 || (h==1&&mate[s]%W<W/2)', 'if(h==5 || (h==1&&board[mate[s]]==2)')
    code=code.replace('if(m.z.p[potAt(mate[t])]>20)add(t);','if(m.z.p[potAt(mate[t])]>20||m.z.p[potAt(mate[t])]<10)add(t);')
    src=D/'local.cpp'
    src.write_text(code)
    subprocess.run(['g++','-std=c++17','-O3','-I'+str(V/'src'),str(src),'-o',str(exe)],check=True)

def best():
    a=np.load(R/'base/skills.npz')
    row=min(range(len(a['poses9'])),key=lambda i:a['orders9'][i,12])
    return a['poses9'][row].tolist(),a['move9'][row,:391].tolist()

def check(s,actions,k):
    z=(*s,1,1,(23,23),())
    times=[]
    for t,c in enumerate(actions,1):
        z,r=step(k,z,*divmod(c,6))
        times.extend([t]*r)
    return times

def one(pair):
    n,cut,width,start,path,guide=pair
    m=maps[9]
    k=kitchen(initial(m,0))
    rng=random.Random(717344+n*321)
    p=[14.2,16.9,7.1,6.5,.075,2.8,.001,5.35]
    p=[v*rng.uniform(.8,1.20) for v in p]
    prefix=path[:cut]
    data=f"{k.w} {len(m['grid'])}\n"+'\n'.join(l.replace(' ','.') for l in m['grid'])+f"\n{width} {391-cut} {n} {start[0]} {start[1]}\n"+' '.join(map(str,p))+'\n'+str(cut)+' '+' '.join(map(str,prefix))+'\n'
    data+=str(guide)+' '+' '.join(map(str,path[cut:]))+'\n'
    t0=time.perf_counter()
    res=subprocess.check_output([exe],input=data.encode()).decode().split()
    p=res[-1]
    path=prefix+[int(a)*6+int(b)for a,b in zip(p[::2],p[1::2])]
    ticks=check(start,path,k)
    dt=time.perf_counter()-t0
    print(n,cut,len(ticks),ticks[-4:],round(dt,2),flush=True)
    return dict(n=n,cut=cut,width=width,start=start,actions=path[:ticks[-1]],times=ticks)
if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('--compile',action='store_true')
    c.add_argument('--name',default='local')
    c.add_argument('--width',type=int,default=22000)
    c.add_argument('--cuts',type=int,nargs='+',default=[320,290,263,239,218,187,160,143,119,98,62,40,0])
    c.add_argument('--rounds',type=int,default=2)
    c.add_argument('--offset',type=int,default=0)
    c.add_argument('--guide',type=float,default=0)
    c.add_argument('--swap',action='store_true')
    a=c.parse_args()
    if a.compile:compile_search()
    s,path=best()
    if a.swap:
        s=s[::-1]
        path=[x//6+6*(x%6) for x in path]
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(one,[(j+a.offset,t,a.width,s,path,a.guide)for j,t in enumerate(a.cuts*a.rounds)]))
    (D/(a.name+'.json')).write_text(json.dumps(rows))
