from pathlib import Path
p=Path('route.hpp').read_text()
p=p.replace('int potLater[2][8][E+1];','uint16_t delayed[2*F][E+1];U extra[2*F][E+1];')
p=p.replace("if(fac[j]=='P')o.potLater[p][potIndex[j]][dt]=dst;","o.delayed[k][dt]=dst+1;")
p=p.replace("if(fac[j]!='P'&&o.pos[p*F+j].dt>=0)continue;","")
p=p.replace('    return key;\n}',r'''
    for(int p=0;p<2;p++)for(int j=0;j<K;j++){
        int k=p*F+j;
        int st=o.first[k].dt;
        if(st<0)continue;
        for(int e=max(1,st);e<=E;e++){
            if(!o.delayed[k][e])continue;
            int n=e;
            auto a=geo[o.delayed[k][e]-1].g;
            for(int u=e+1;u<=E;u++){
                a.simB=a.facesB;
                a.facesB=ready(a.cellsB)&~targets[place[j]];
                a.cellsB=nearby(a.cellsB)&~one(place[j]);
                auto b=geo[o.delayed[k][u]-1].g;
                if((b.cellsB&~a.cellsB)||(b.facesB&~a.facesB)||(b.simB&~a.simB)){
                    o.extra[k][e]|=one(u);
                    a=b;n=u;
                }
            }
            if(fac[j]!='P')break;
        }
        // A second interaction on this tick completes a pair. Delaying by
        // a tick is useful when the physically first chef must act first.
        if(st==0)o.extra[k][0]=one(1)|o.extra[k][1];
    }
    return key;
}''')
Path('delay.hpp').write_text(p)
p=Path('solve.cpp').read_text().replace('"route.hpp"','"delay.hpp"')
p=p.replace("a.dest=g.potLater[p][potIndex[j]][dt];","a.dest=g.delayed[k][dt]-1;")
p=p.replace("int nt=t+dt;",r'''int earliest=dt;
            U all=one(dt);
            if(beam>0)all|=g.extra[k][dt]&(one(min(E+1,dt+beam+1))-1);
            EVERY(tt,all){
            dt=tt;
            a.dest=g.delayed[k][dt]-1;
            if(a.dest<0)continue;
            if(dt)ori=p&&z.ori?3-z.ori:z.ori;
            int nt=t+dt;''')
p=p.replace('buckets[nt].push_back({v,uint8_t(p),uint8_t(j),path});','buckets[nt].push_back({v,uint8_t(p),uint8_t(j),path});\n            }')
Path('delay.cpp').write_text(p)

