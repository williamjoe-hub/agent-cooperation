from pathlib import Path
p=Path('delay.cpp').read_text().replace('    if(m==7){',r'''
    if(m==9){
        int x=pose[j]/4%9;
        int r=site[j];
        if(h==1&&r%9==3)return x==(sale?2:4);
        if(h==1&&r%9==5)return x==(sale?4:6);
        if(h==2&&mode>=3&&r==41)return sale?(x!=4):true;
        return false;
    }
    if(m==7){''')
p=p.replace('            int u=fac[j];',r'''
            int u=fac[j];
            if(m==9){
                int x=pose[j]/4%9;
                if(!h){
                    if(!p&&pose[g.g.a]/4%9==2&&u!='O')continue;
                    if(u=='B'&&mode!=0&&(z.a==2||z.b==2)&&!((z.p<=20&&z.q<=20)||(z.p==21||z.q==21)))continue;
                    if(u=='B'&&mode!=0&&z.p>21&&z.q>21)continue;
                }else if(h==1){
                    if(u=='P'&&pose[j]/4==33&&mode<2)continue;
                    if(!p){
                        int from=pose[g.g.a]/4%9;
                        if(from==1&&x!=2&&pose[j]/4!=31)continue;
                        if(from==4&&u=='W'&&x!=4)continue;
                        if(from==6&&u!='P')continue;
                    }
                }
            }''')
p=p.replace('        St s={uint16_t(freeInitial(j)),0,','        if(m==9&&fac[j]!=\'O\')continue;\n        St s={uint16_t(freeInitial(j)),0,')
Path('room.cpp').write_text(p)
Path('room.in').write_text(Path('test9.in').read_text().replace('6 12 21 30 14 23 41','5 12 21 30 14 23'))


