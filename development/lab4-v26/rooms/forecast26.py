from b26 import *
import subprocess
def build():
    x=(W/'act/story26.cpp').read_text()
    extra=r'''
        while(used<368)add(0);
        // Estimate which station a cook is currently approaching, then compare three steps of traffic.
        int dest=-1,minimum=100;
        auto offer=[&](int c,int bias){
            if(c<0||r[c].d>=90)return;
            int score=r[c].d*2+bias;
            if(score<minimum)minimum=score,dest=c;
        };
        if(mate==9)offer(17,0);
        if(mate==3||mate==5){
            for(int u=0;u<2;u++){
                int hot=z.stage[u];
                if(mate==3&&hot>20)offer(design[u],hot-21);
                if(mate==5&&hot<=20)offer(design[u],hot/2);
            }
        }
        if(mate==1){
            if(need>0)offer(9,0);
            if(busy&&hand!=5)offer(61,l/2-6);
            for(int c=0;c<length;c++){
                int v=z.stock[c];
                if(v==9)offer(c,-35);
                if(v==3&&need)offer(c,-3);
                if(v==5&&busy&&hand!=5)offer(c,l/2-7);
            }
        }
        int future[4]={q};
        for(int a=1;a<=3;a++){
            int u=future[a-1];
            future[a]=dest<0?adj[u][q%4]:adj[u][paths(u)[dest].first];
        }
        for(int a=0;a<12;a++){
            int c=target[a],v=s,cross=0,front=0,through=0;
            if(c<0||p[c].d>=90){for(int x=0;x<4;x++)add(0);continue;}
            for(int b=1;b<=3;b++){
                int u=adj[v][paths(v)[c].first];
                if(u/4==future[b]/4)cross++;
                if(u/4==future[b-1]/4&&v/4==future[b]/4)front++;
                if(u/4==q/4)through++;
                v=u;
            }
            add(cross>0);add(front>0);add(through>0);add(c==dest);
        }
        for(int c:{9,61,6,32,17,12,21,30,39,14})add(c==dest);
        add(memo.hold[1]>35);add(memo.hold[1]>70);
        add(memo.total[1][5]>1);add(memo.total[1][3]>1);
        add(memo.total[1][0]>memo.total[1][2]+2);
        add(memo.total[1][1]>memo.total[1][3]+2);
        add(memo.total[1][2]>2*memo.total[1][4]+3);
        add((q/4>=47&&q/4<=51)&&memo.still[1]>=4);
        add((s/4>=47&&s/4<=51)&&memo.still[0]>=4);
        add(future[1]/4==s/4);add(future[2]/4==s/4);add(future[3]/4==s/4);
        for(int a=0;a<4;a++){
            add(adj[s][a]/4==future[1]/4);
            add(adj[s][a]/4==future[2]/4);
        }
'''
    x=x.replace('constexpr int NIN=368','constexpr int NIN=448').replace('        return used;',extra+'        return used;')
    (W/'act'/'tray26.cpp').write_text(x+'''
using forkmemory=Canto;
#include "resume25.h"
''')
    for name,s in [('granary',1100),('basilica',1200),('clove',1500)]:
        p=dict(np.load(W/'act'/name/f'net{s}.npz'))
        p['A']=np.pad(p['A'],((0,80),(0,0)))
        np.savez_compressed(W/'act'/('pad_'+name+'.npz'),**p)
    args=['g++','-std=c++17','-O3','-ffast-math','-fno-strict-aliasing','-march=haswell','-static','-shared','act/tray26.cpp','-o','act/tray26.dll']
    subprocess.run(args,check=True)
if __name__=='__main__':guard(4200);build()

