from lab24 import *
import subprocess
def transform():
    s=(D/'crew24.cpp').read_text()
    a=s.index('void expectation24(')
    b=s.index('inline int add24(',a)
    s=s[:a]+'#include "persistence24.hpp"\n'+s[b:]
    def replace(t,r):
        nonlocal s
        assert s.count(t)==1,t
        s=s.replace(t,r)
    replace('expectation24(z,u.p);','new24(z,u.p);')
    replace('net24.reserve(capacity+8);','net24.reserve(capacity+8);weightsMode=atoi(argv[13]);initial24();')
    replace('        expand24(limit);','        if(phase)refresh24();\n        expand24(limit);')
    replace('    for(int e=0;e<episodes;e++){\n        int id=', '    for(int e=0;e<episodes;e++){\n        int who=gen()%countpg; int id=')
    replace('        bool natural=e%3!=1||states24.empty();','        bool natural=e%6!=1||states24.empty();')
    x=s.index('            if((mode24&16)&&e%4<3)')
    y=s.index('            int r=dyn(z,a,b);',x)
    s=s[:x]+"""            if(e%8!=0){
                b=pgset[who].sample(z,t,e%7==0?1.19f:1.0f);
                if(natural && !final && (t<55||e%3!=0))register24(z,id,who);
            }
"""+s[y:]
    replace('rollout24(final?8200:3500','rollout24(final?4800:4200')
    replace('    for(auto&u:net24){\n        if(u.best<0)continue;','    for(auto&u:net24){\n        if(u.best<0)continue;')
    replace('        if(!w&&u.z.items!=0)continue;','        if(w<2&&u.z.items!=0)continue;')
    replace('            if(k%8==7)','            if(k%8==7)')
    (D/'grow24.cpp').write_text(s,encoding='utf8',newline='\n')
    subprocess.run(['g++','-O3','-ffast-math','-fno-strict-aliasing','-march=haswell','-static','-std=c++17','grow24.cpp','-o','grow24.exe'],cwd=D,check=True)
if __name__=='__main__':transform()
