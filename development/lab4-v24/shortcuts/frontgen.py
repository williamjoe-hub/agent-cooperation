from pathlib import Path
from front import frontier
p=Path('sprint.cpp').read_text()
p=p.replace('uint8_t a,b,p,q,sc,ori;','uint8_t a,b,p,q,sc,ori,gate=0;')
p=p.replace('return k;\n}','return k|(L(z.gate)<<44);\n}')
p=p.replace('int earliest=dt;',r'''
            if(p&&z.gate){
                if(u!=(z.gate>31?'B':'O'))continue;
                dt=max(dt,(z.gate&31)-t);
                if(dt>E||!g.delayed[k][dt])continue;
            }
            int earliest=dt;''')
p=p.replace('if(p)swap(v.a,v.b);','if(p){swap(v.a,v.b);v.gate=0;}')
i=p.index("    for(int j=0;j<K;j++)if(fac[j]=='O'||fac[j]=='B'){")
j=p.index('    for(int t=1;t<=HORIZ;t++){',i)
entries=list(frontier())
strs=','.join('{'+','.join(map(str,v))+'}'for v in entries)
p=p[:i]+r'''
    const int patterns[][4]={'''+strs+r'''};
    for(auto &ord:patterns)for(int p=0;p<2;p++){
        for(int j=0;j<K;j++)if(pose[j]==ord[p]){
            int tg=ord[2+1-p]+1+(ord[1-p]==187?32:0);
            int t=ord[2+p]+1;
            St s={uint16_t(freeInitial(j)),0,uint8_t(fac[j]=='O'?1:2),0,23,23,0,uint8_t(p+1),uint8_t(tg)};
            buckets[t].push_back({s,0,uint8_t(j),-1});
        }
    }
'''+p[j:]
Path('front.cpp').write_text(p)

