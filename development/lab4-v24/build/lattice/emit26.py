from pathlib import Path
D=Path(__file__).resolve().parent
def patch(s,p,q):
    assert p in s,p
    return s.replace(p,q)
s=(D.parent/'macro/train25.py').read_text('utf8')
s=s.replace('train25','train26').replace('invent24','lattice26').replace('play25','play26').replace('config24','config26')
s=s.replace("HOME/'prefix24.h',D/'active/gym24.cpp'","HOME/'online26.h',D/'macro/prefix24.h',D/'macro/invent24.cpp',D/'active/gym24.cpp'")
s=patch(s,'224,80,1.05),(80,48,1.12),(48,10,.12','384,96,1.05),(96,64,1.12),(64,24,.12')
s=patch(s,'if j==10:a[:,9]*=6.','if j==24:a[:,16]*=6.')
s=patch(s,'n*400,224','n*400,384').replace('n*400,9','n*400,16')
s=patch(s,'y[:,:9]+h','y[:,:16]+h')
s=patch(s,'y[:,9]\n','y[:,16],y[:,17:]\n')
s=patch(s,'_,_,p,v=forward','_,_,p,v,_=forward')
s=patch(s,"with np.load(HOME/args.load)as f:self.f=[f[k] for k in 'AaBbCc']",'''with np.load(HOME/args.load)as f:old=[f[k] for k in 'AaBbCc']
            if old[-1].shape==self.f[-1].shape:self.f=old
            else:
                assert old[-1].shape==(10,)
                for j in (0,1,2,3):
                    w=old[j];z=self.f[j];z*=.18
                    z[tuple(slice(0,d)for d in w.shape)]=w
                for j in (4,5):
                    w=old[j];z=self.f[j];z*=.07
                    if w.ndim==1:z[:9]=w[:9];z[16]=w[9]
                    else:z[:48,:9]=w[:,:9];z[:48,16]=w[:,9]''')
s=patch(s,"total=event-.005*y[:,4]",'''total=event-.005*y[:,4]
        local=y[:,[5,7,8,9,11,12,14]]
        aux=np.empty_like(local)
        future=np.zeros((n,7),'f')''')
s=patch(s,"adv[pos]=prev[valid]=diff[pos]+prev[valid]*cont[pos]",'''adv[pos]=prev[valid]=diff[pos]+prev[valid]*cont[pos]
            aux[pos]=future[valid]=local[pos]+(.965**y[pos,4])[:,None]*future[valid]
        aux=np.log1p(aux)''')
s=patch(s,'a,b,pred,val=forward','a,b,pred,val,est=forward')
s=patch(s,'len(sel),10','len(sel),24').replace('dz[:,:9]','dz[:,:16]').replace('dz[:,9]','dz[:,16]')
s=patch(s,"dz/=len(sel)","dz[:,17:]=args.aux*(est-aux[sel])\n                dz/=len(sel)")
s=patch(s,"q.add_argument('--value',type=float,default=.32)","q.add_argument('--aux',type=float,default=.11)\n    q.add_argument('--value',type=float,default=.29)")
s=s.replace("('step25',[P,I,I,I,P,P,P],I),","")
s=patch(s,'class Training:', '''class Training:''')
s=patch(s,'functools.lru_cache(12)(tables)','functools.lru_cache(36)(tables)')
s=s.replace('from lab24 import *','from lab24 import *')
s=patch(s,"'focus':[w]","'focus':[w],'broad':[v,w,w,ps[1],ps[2]]")
s=patch(s,"'focus':a[:5]","'focus':a[:5],'broad':a[:10]+pgfiles(m)[12:40:3]+b")
s=patch(s,"g.uniform(.8,1.24,n)","g.uniform(.8,1.28,n)")
(D/'train26.py').write_text(s,'utf8',newline='\n')
s=(D.parent/'macro/eval25.py').read_text('utf8').replace('from train25 import','from train26 import').replace('eval25','eval26').replace('config24','config26').replace("dll='eval26'","dll='lattice26'")
s=s.replace("if total:print('per game',group,[(name,round(np.mean(v),4),sum(x==0 for x in v))for name,v in total.items()],flush=True)","if total:print('per game',group,[(name,round(float(np.mean([x for x in v if x>=0])),4) if max(v)>=0 else None,sum(x==0 for x in v))for name,v in total.items()],flush=True)")
(D/'eval26.py').write_text(s,'utf8',newline='\n')

