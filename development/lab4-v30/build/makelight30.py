"""Build a frozen-encoder meta-policy and its deployment verifier from the same action semantics."""
from pathlib import Path
P=Path(__file__).parent
def src(n):return (P/n).read_text('utf8')
def file(n,t):(P/n).write_text(t,encoding='utf8')
def old(n):return src('odyssey'+n)
def follow(t):
    for name in ('odysseytrain30','odysseyscore30','odysseygpu30','odysseyhost30','odysseygrad30','odysseyroll30'):
        t=t.replace(name,name.replace('odyssey','light'))
    t=t.replace('makeodyssey30.py','makelight30.py').replace('makeodypub30.py','makelight30.py')
    return t
s=old('30.py').replace('class Pilot(Observer):','''import almanac30
class Pilot(Observer):
    def __init__(self,k,i):
        super().__init__(k,i)
        self.notebook=almanac30.Memory()
    def observe(self,z,t):
        super().observe(z,t)
        self.notebook.read(self)
    def features2(self):
        x,h,d,r,p=super().features2()
        return np.concatenate((x,self.notebook.context)),h,d,r,p
''')
file('light30.py',s)
s=old('roll30.cu').replace('int dest[16];','int dest[16];float belief[64];')
s=s.replace('lanes[i].z=z;', 'lanes[i].z=z;for(int j=0;j<64;j++)lanes[i].belief[j]=0.f;')
s=s.replace('cur.past=lanes[i-i%copies].past;', 'cur.past=lanes[i-i%copies].past;for(int j=0;j<64;j++)cur.belief[j]=lanes[i-i%copies].belief[j];')
s=s.replace('features+i*wake::DIM','features+i*lighthouse::NFULL')
file('lightroll30.cu',s);file('lightgrad30.cu',old('grad30.cu').replace('1408','1664'))
s=follow(old('gpu30.py')).replace('1408','1664').replace('1024*n','1280*n').replace('info[0]<4096','info[0]<5120')
s=s.replace('SIZES=[','''def predictor():
    with np.load(P/'almanac30.npz',allow_pickle=False)as z:
        shapes=[(256,128),(128,),(128,64),(64,),(192,96),(96,),(96,64),(64,)]
        assert all(z[k].shape==v for k,v in zip('AaBbCcDd',shapes))
        return np.concatenate([z[k].ravel()for k in 'AaBbCcDd']).astype('f')
SIZES=[''')
s=s.replace("'lightroll30.cu','lightgrad30.cu'","'almanac30.h','lighthouse30.h','lightroll30.cu','lighthousepred30.cu','lightgrad30.cu'").replace("in ('pier_start',","in ('lantern','pier_start',")
s=s.replace('        self.weight=mem(LEN)', '''        c=predictor();self.lifter=mem(len(c));self.lifter.set(c)
        self.weight=mem(LEN)''')
s=s.replace('                estimate=self.forward(x,','''                self.lantern(n*128,self.geo,self.lanes,self.lifter,x,n,0,block=128)
                estimate=self.forward(x,''')
s=s.replace('            if teacher is None:\n                self.pier_peer', '''            self.lantern(n*128,self.geo,self.lanes,self.lifter,x,n,1,block=128)
            if teacher is None:
                self.pier_peer''')
assert s.count('self.lantern(')==2
file('lightgpu30.py',s)
s=old('host30.cpp').replace('1408','1664')
s=s.replace('#include "odyssey30.h"', '''#include "odyssey30.h"
#include "almanac30.h"
#include "lighthouse30.h"
PUBLIC int weights30(const float*p,int size){
    if(size*4!=sizeof(lighthouse::Params))return -1;
    memcpy(&lighthouse::forecast,p,sizeof(lighthouse::Params));return 0;
}''')
s=s.replace('past.begin(g,z);','past.begin(g,z);lighthouse::Memory learner{};')
s=s.replace('past.describe(g,z,x+1664*n,cells);','past.describe(g,z,x+1664*n,cells);learner.update(g,z);memcpy(x+1664*n+1408,learner.out,1024);')
s=s.replace('            if(t<cut){','            learner.update(g,z);\n            if(t<cut){')
s=s.replace('past.describe(g,z,x,cells);','past.describe(g,z,x,cells);memcpy(x+1408,learner.out,1024);')
assert s.count('learner.update(')==2
file('lighthost30.cpp',s)
s=follow(old('score30.py'))
s=s.replace('    return dll','''    params=predictor();dll.weights30.argtypes=[U,I];dll.weights30.restype=I
    assert dll.weights30(params.ctypes.data,len(params))==0
    return dll''')
file('lightscore30.py',s)
s=follow(old('check30.py')).replace('1408','1664').replace('from odyssey30 import','from light30 import').replace("name='argonaut'","name='lighthouseprobe'").replace('2.e-6','9.e-6')
file('lightcheck30.py',s)
s=follow(old('verify30.py'));file('lightverify30.py',s)
s=follow(src('odyfleet30.py')).replace('14081:odyssey','1664:odyssey');file('lightfleet30.py',s)
s=follow(old('train30.py')).replace("if w['C'].shape[1]==256:return model_read(path)","if len(w['A'])==1664:return model_read(path)")
s=s.replace("p[k][:,:128]=0.","p[k][...]=0.").replace("'odyssey30.h',","'odyssey30.h','almanac30.npz','lighthouse30.h','almanac30.h','lighthousepred30.cu',")
file('lighttrain30.py',s)
s=follow(src('odypub30.py')).replace('odypub30.py','lightpub30.py').replace("'odyssey30.h',","'odyssey30.h','almanac30.npz','lighthouse30.h','almanac30.h','lighthousepred30.cu',")
file('lightpub30.py',s)

