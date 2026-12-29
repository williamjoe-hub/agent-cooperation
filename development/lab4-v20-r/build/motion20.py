from input20 import *
source=(D/'future20.cpp').read_text()
source=source.replace('#include "dense19.h"', '#include "dense19.h"\n#include "motion20.h"').replace('    if(kind==0){','''    if(kind==3){
        for(int j=0;j<6;j++)actors[j].sample(z,j%2,p);
        for(int a=0;a<6;a++)p[a]/=6;
    }else if(kind==0){''').replace('    if(kind==2)readpg','    if(kind==3){ifstream f(out+".bin",ios::binary);f.read((char*)actors,sizeof actors);assert(f.good());}\n    if(kind==2)readpg')
(D/'response20.cpp').write_bytes(source.encode())
src=(D/'improve20.py').read_text().replace('future20','response20').replace('    records=read','    G=1 if g==3 else g\n    records=read').replace('m}-{g}','m}-{G}').replace("m}-{G}.json').exists()","m}-1.json').exists()").replace('    if g==2:',"""    if g==3:
        with out.with_suffix('.bin').open('wb')as fd:
            for name in ('neural','drift','sky','sous','indigo','oak'):
                a=panel(name)
                for x in a.weights:np.asarray(x,'<f4').tofile(fd)
                np.asarray([a.temperature,a.noise],'<f4').tofile(fd)
    if g==2:""")
exec(compile(src,'improve20.py','exec'))

