"""Resolve explicit predicted vertex collisions and let oncoming traffic clear the aisle."""
from pathlib import Path
P=Path(__file__).resolve().parent
def source(version):
    text=(P/'pier30.h').read_text()
    change=r"""
        // A previous bump plus the teammate's new heading identifies a contested vertex.
        // The space is still empty, so blocking only the occupied square cannot make progress.
        const int mode=PASSMODE;
        bool contested=w==maybe&&w!=other&&w!=me;
        bool intent=maybe==me;
        bool crossing=contested&&(blocked[0]||((mode&2)&&still[1]<1)||((mode&4)&&still[1]<3));
        if(mode&&crossing){
            if(mode&1){
                int avoid=walk(g,s,c,maybe),move=first(avoid),to=go(g,s,move)/4;
                if((avoid&127)<=d+((mode&8)?2:0)&&to!=other&&to!=maybe&&to!=me)return move;
            }
            if(!(mode&16)||blocked[0])return 4;
        }
        if(mode&&w==other&&intent&&((mode&4)||blocked[0]||((mode&2)&&!still[1]))){
            int route=walk(g,s,c,other);
            if((route&127)<=d+((mode&8)?5:3)&&first(route)!=a)return first(route);
            int alt=4,cost=200;
            for(int j=0;j<4;j++){
                int v=go(g,s,j),f=v/4;
                if(f==me||f==other)continue;
                int degree=g[100+f];
                int x=dist(g,v,c)-3*degree+int(f==prior[0])+(degree<=1?4:0);
                if(x<cost){cost=x;alt=j;}
            }
            if(alt!=4)return alt;
        }
        if((mode&32)&&w==other&&maybe!=me&&maybe!=other&&!still[1]&&!blocked[0]){
            // A moving teammate is very likely to vacate its current cell.
            return a;
        }
        if((mode&64)&&w==other&&maybe!=me&&still[1]<=1&&blocked[0]==0){
            int route=walk(g,s,c,other);
            if((route&127)<=d+1)return first(route);
            return a;
        }
        if((mode&128)&&w==other&&still[1]>=4){
            int route=walk(g,s,c,other);
            if((route&127)<90)return first(route);
        }
"""
    text=text.replace('        int conflict=w==other||w==maybe;',change.replace('PASSMODE',str(version))+'\n        int conflict=w==other||w==maybe;')
    return text
def build():
    q=(P/'piercomp30.cpp').read_text()
    q=q.replace('#include "pier30.h"','int passMode=0;\nPUBLIC void set30(int v){passMode=v;}\n'+source('passMode'))
    (P/'pierpass30.cpp').write_text(q)
if __name__=='__main__':build()
