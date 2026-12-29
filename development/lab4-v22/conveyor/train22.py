from test22 import *
import input21 as x,subprocess,struct,itertools
from concurrent.futures import ThreadPoolExecutor
OLD22=V21/'build'
save=D/'train'
save.mkdir(exist_ok=True)
exe=D/'orbit22.exe'
def build():
 peer=(OLD22/'peer19.h').read_text()
 peer=peer.replace('float pcost[MAXC];','float pcost[MAXC],relay22[MAXC];')
 peer=peer.replace('put(!ownRole);put(0);put(0);','put(!ownRole);put(feeder[s]);put(!bridges.empty());')
 peer=peer.replace('put(0);put(0);put(0);put(on+', 'int fcount=0,na=-1,nb=-1,va=INF,vb=INF;for(int x:bridges)if(get(z.items,x)==1){fcount++;int r=reach[x][s],d=r+relay22[x];if(r<va)va=r,na=x;if(d<vb)vb=d,nb=x;} put(.25f*fcount);put(fcount>1);put(fcount>0);put(on+')
 peer=peer.replace('put(g==1);','put(g==1&&!feeder[q]);').replace('add(nearest);add(-1);add(-1);','add(nearest);add(na);add(nb);')
 peer=peer.replace('cin>>isRing;', 'cin>>isRing;for(int x:bridges)cin>>relay22[x];')
 (D/'peer22.h').write_text(peer)
 s=(OLD22/'orbit21.cpp').read_text().replace('peer19.h','peer22.h')
 s=s.replace("ownRole=0;","ownRole=playRole;").replace("int mode21,","int playRole;int mode21,").replace("string name=argv[1];","playRole=ownRole=atoi(argv[10]);string name=argv[1];").replace('ownRole=j%2;','ownRole=playRole;')
 s=s.replace('if(h==3)return useful[t]||!need;', 'if(feeder[s])return useful[t];if(h==3)return useful[t]||!need;')
 (D/'orbit22.cpp').write_text(s)
 subprocess.run(['g++','-static','-std=c++17','-O3','-march=haswell','-fno-strict-aliasing','-ffast-math','-I'+str(x.V/'src'),'-I'+str(OLD22),str(D/'orbit22.cpp'),'-o',str(exe)],check=True)
def demo(m,i):
 with open(save/f'{m}_{i}.demo','wb') as f:
  for file in DUMP.glob(f'{m}_*_993161_4_2_0_base_{i}.trace'):
   for ep in json.loads(file.read_bytes()):
    for t,z in enumerate(ep):
     if len(z[5])>3 or any(h==9 for c,h in z[5]): continue
     items=0
     for c,h in reversed(z[5]):items=(items<<8)+c+128*(h==5)
     key=(items<<34)|(z[i]<<25)|(z[1-i]<<16)|((z[2+i]//2)<<13)|((z[3-i]//2)<<10)|(z[4][0]<<5)|z[4][1]
     f.write(struct.pack('<QBBHI',key,z[6+i],z[7-i],t,z[8]))
 return (save/f'{m}_{i}.demo').read_bytes()
def train(t):
 m,g,i=t
 p=save/f'{tag}{m}_{g}_{i}'
 now=time.monotonic()
 p.with_suffix('.demo').write_bytes(inputs[m,i])
 args=[str(exe),p,g,int(sys.argv[2]),'-1',3 if m!=3 else 1,{2:13,3:17,8:7}[m],.987,.45,250,i]
 with p.with_suffix('.log').open('wb')as f:
  proc=subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.PIPE,input=x.prepare(str(m),bank))
 if proc.returncode:raise ValueError((p,proc.returncode,proc.stderr.decode(errors='replace')))
 print(p.name,time.monotonic()-now,p.with_suffix('.log').read_text().splitlines()[-1],flush=True)
if __name__=='__main__':
 tag=sys.argv[1]
 modes=[(int(m),int(g),i) for m,g in sys.argv[3:] for i in (0,1)]
 if not exe.exists() or os.environ.get('REBUILD'):build()
 inputs={(m,i):demo(m,i) for m,i in set((m,i)for m,g,i in modes)}
 print({k:len(v)//16 for k,v in inputs.items()},flush=True)
 bank=x.makepool()
 makeboard=x.makeboard
 def board22(m):
  k=kitchen(initial(m,1))
  lines=makeboard(m).splitlines()
  lines[2+len(m['grid'])]+=' '+' '.join(str(k.relay[c])for c in k.bridge)
  return '\n'.join(lines)
 x.makeboard=board22
 with ThreadPoolExecutor(1)as pool:list(pool.map(train,modes))

