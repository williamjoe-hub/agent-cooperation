"""Create a separate actor/learner with action-dependent transport costs.
Existing variants are never edited, and all runtime features have a Python equivalent.
"""
from pathlib import Path
B=Path(__file__).resolve().parent
def gen(old,new,edits):
    text=(B/old).read_text('utf8')
    for before,after in edits:
        assert before in text,(old,before)
        text=text.replace(before,after)
    if new.endswith('.py'):compile(text,new,'exec')
    (B/new).write_text(text,encoding='utf8')
use=[('jun::evaluate(','transit::score(')]
gen('odysseyhost30.cpp','transithost30.cpp',use+[
 ('#include "odyssey30.h"','#include "odyssey30.h"\n#include "transit30.h"'),
 ('1408','1792'),('1312','1568'),('256','288'),
 ('past.describe(g,z,x+1792*n,cells);','past.describe(g,z,x+1792*n,cells);transit::apply(g,z,x+1792*n,prior+1568*n,cells);'),
 ('past.describe(g,z,x,cells);','past.describe(g,z,x,cells);transit::apply(g,z,x,h,cells);')])
gen('odysseyroll30.cu','transitroll30.cu',use+[
 ('NC=256;','NC=288;'),('wake::DIM','transit::WIDTH'),('strait::NS','transit::STRIDE'),
 ('cur.past.describe(g,cur.z,x,cur.dest);','cur.past.describe(g,cur.z,x,cur.dest);\n        transit::apply(g,cur.z,x,prior+i*transit::STRIDE,cur.dest);')])
gen('odysseygrad30.cu','transitgrad30.cu',use+[
 ('1408','1792'),('strait::NS','transit::STRIDE'),('*256','*288'),
 ('    for(int j=0;j<jun::Q;j++){','''    for(int i=0;i<16;i++){
        float t=0.f;
        for(int r=0;r<16;r++)t+=h[1312+r*16+i]*d[r];
        d[256+i]=.31f*t;
        d[272+i]=0.f;
    }
    for(int j=0;j<jun::Q;j++){''')])
gen('odysseygpu30.py','transitgpu30.py',[
 ('1408','1792'),('1312','1568'),('96,256','96,288'),('(256,)','(288,)'),('(n,256)','(n,288)'),
 ("'odysseyroll30.cu','odysseygrad30.cu'","'transit30.h','transitroll30.cu','transitgrad30.cu'"),
 ('self.geo=mem(mix.GEO)','self.geo=mem(mix.GEO+41472)'),
 ('import mingle30 as mix','import mingle30 as mix\nimport transitmap30 as road')])
gen('regattamap30.py','transitboard30.py',[
 ('import mingle30 as mix','import mingle30 as mix\nimport transitmap30 as road'),
 ('g=mix.local(k,g)','g=road.encode(k,mix.local(k,g))')])
gen('odysseytrain30.py','transittrain30.py',[
 ('from odysseygpu30','from transitgpu30'),('from regattamap30','from transitboard30'),
 ("if w['C'].shape[1]==256:return model_read(path)","if len(w['A'])==1792:return model_read(path)\n        if w['C'].shape[1]==256:\n            assert len(w['A'])==1408\n            p=model_split(model_init(cfg.seed))\n            for k in 'AaBbCc':\n                p[k][:]=0\n                p[k][tuple(slice(j)for j in w[k].shape)]=w[k]\n            return tr.joined(p.values())"),
 ("'odysseytrain30.py'","'transittrain30.py','transitboard30.py','transitmap30.py','transit30.h','transitgpu30.py','transitgrad30.cu','transitroll30.cu','maketransit30.py'")])
gen('odypub30.py','transitpub30.py',[
 ('from odysseygpu30','from transitgpu30'),('from odysseytrain30','from transittrain30'),
 ('import mingle30 as mix','import mingle30 as mix\nimport transitmap30 as road'),
 ('net.geo.set(mix.local(k,g))','net.geo.set(road.encode(k,mix.local(k,g)))'),
 ("'odypub30.py'","'transitpub30.py','transitboard30.py','transitmap30.py','transit30.h','transitgpu30.py','transitgrad30.cu','transitroll30.cu','maketransit30.py','transittrain30.py'")])
gen('odysseyscore30.py','transitscore30.py',[
 ('from odysseygpu30','from transitgpu30'),('odysseyhost30.dll','transithost30.dll'),
 ('return geo,meta,draws','return road.encode(k,mix.local(k,geo)),meta,draws')])
gen('odyfleet30.py','transitfleet30.py',[
 ('import odysseyscore30 as odyssey','import odysseyscore30 as odyssey\nimport transitscore30 as transit'),
 ('    k,board,g=layout(spec)','    k,board,g=layout(spec)\n    g=transit.road.encode(k,transit.mix.local(k,g))'),
 ('1920:galley','1792:transit,1920:galley')])
gen('odysseyverify30.py','transitverify30.py',[
 ('odysseyscore30','transitscore30'),('net.geo.set(mix.local(k,geo))','geo=road.encode(k,mix.local(k,geo));net.geo.set(geo)')])
gen('odysseycheck30.py','transitcheck30.py',[
 ('odysseyscore30','transitscore30'),('from odyssey30','from transit30'),
 ('1408','1792'),('1312','1568'),("name='argonaut',tick=600","name='wagonpilot',tick=3"),
 ('    with np.load(demo)as f:', '    geo=road.encode(k,mix.local(k,geo))\n    with np.load(demo)as f:'),
 ('ha[1040:1200]=xa[896:1056]','ha[1040:1200]=xa[896:1056];ha[1312:]=xa[1408:1664]')])
gen('odyssey30.py','transit30.py',[
 ('class Pilot(Observer):','''from transitmap30 import vector
class Pilot(Observer):
    def features2(self):
        x,h,d,r,p=super().features2()
        return np.concatenate((x,vector(self,d,h))),h,d,r,p
'''),
 ('forecast(y)@y[192:].reshape(4,16)','forecast(y)@y[192:256].reshape(4,16)'),
 ('logits=h+y[:16]+.22*(r@y[32:96])','logits=h+y[:16]+.22*(r@y[32:96])+.31*(x[1408:1664].reshape(16,16)@y[256:272])')])
gen('odyTest30.py','transitTest30.py',[
 ('odyssey30,wake30','transit30,odyssey30,wake30'),
 ('h=odyssey30 if','h=transit30 if len(weights(cfg[0])[0])==1792 else odyssey30 if')])
print('generated transit actor')
