"""Prepare memory-efficient finite horizon MDP with a reversible on-counter stash."""
from pathlib import Path
s=Path('atlas24.cpp').read_text()
i=s.index('    int canon(');j=s.index('    void build(',i)
s=s[:i]+s[j:]
s=s.replace('struct Unit{','int slot24;\nstruct Unit{')
s=s.replace('void build(bool left)','void build(bool left,bool player)')
s=s.replace('(h==9&&obj==7);','(h==9&&obj==7)||(player&&h!=9&&mate[s]==slot24);')
s=s.replace('build(side24==0);mateunit.build(side24==1);','build(side24==0,true);mateunit.build(side24==1,false);')
s=s.replace('return ((i*NY+j)*24+z.p[0])*24+z.p[1];','''int v=get(z.items,slot24);
    i+=NX*(v/2);
    return ((i*NY+j)*24+z.p[0])*24+z.p[1];''')
s=s.replace('if(i==5&&!valid(z,0,mate[z.s[0]]))continue;', '''if(i==5){
            int c=mate[z.s[0]];
            if(board[c]==2){
                if(c!=slot24||z.h[0]==9||((z.h[0]==1)==(get(z.items,c)==1)))continue;
            }else if(!valid(z,0,c))continue;
        }''')
s=s.replace('int a=(i==5&&!valid(z,1,mate[z.s[1]]))?4:i;','''bool discard=(z.h[1]==3&&max(z.p[0],z.p[1])<=20)||(z.h[1]==5&&min(z.p[0],z.p[1])>20);
        int a=(i==5&&(board[mate[z.s[1]]]==2||!valid(z,1,mate[z.s[1]]))&&!discard)?4:i;''')
s=s.replace('int r=dyn(t,actions[a],others[b]);','''int r=dyn(t,actions[a],others[b]);
            if(others[b]==5&&((z.h[1]==3&&max(z.p[0],z.p[1])<=20)||(z.h[1]==5&&min(z.p[0],z.p[1])>20)))t.h[1]=1;''')
s=s.replace('struct Plan24{','''struct Latch{
    float prob[6];
    unsigned int head;
    unsigned char act[6],n,m;
    float sharedBonus;
    int grant;
};
struct Row24{''')
s=s.replace('Plan24&out','Row24&out')
s=s.replace('N=NX*NY*TT;','N=3*NX*NY*TT;')
s=s.replace('vector<Plan24>nodes(N);vector<float>v(N),w(N);','''vector<Latch>nodes(N);vector<float>v(N),w(N);
    vector<int> succ;
    succ.reserve(18*N);
    ofstream chance(base24+".prob",ios::binary);
    float penalty=getenv("PENALTY")?atof(getenv("PENALTY")):0.f;
    const char *cached=getenv("PRIOR");
    ifstream from;
    if(cached&&string(cached)!="")from.open(cached,ios::binary);
    bool reuse=from.good()&&from.is_open();''')
s=s.replace('for(int x=0;x<NX;x++)for(int y=0;y<NY;y++){','for(int tray=0;tray<3;tray++)for(int x=0;x<NX;x++)for(int y=0;y<NY;y++){')
s=s.replace('State z={0,{(uint16_t)a.s,(uint16_t)b.s},{(uint8_t)a.h,(uint8_t)b.h},{0,0}};','State z={0,{(uint16_t)a.s,(uint16_t)b.s},{(uint8_t)a.h,(uint8_t)b.h},{0,0}}; if(tray)putItem(z.items,slot24,1+tray*2);')
s=s.replace('make24(z,nodes[i]);','''float pp[6]={};
            if(reuse){from.read((char*)pp,sizeof pp);assert(from.good());}
            else probability24(z,pp,group24);
            chance.write((char*)pp,sizeof pp);
            Row24 row;
            make24(z,row,pp);
            Latch&entry=nodes[i];
            entry.head=succ.size();entry.n=row.n;entry.m=row.m;
            entry.sharedBonus=row.reward[0]-(tray?penalty:0.f);
            entry.grant=-1;
            copy(row.prob,row.prob+row.m,entry.prob);
            for(int a=0;a<row.n;a++){
                entry.act[a]=row.act[a];
                if(row.reward[a]>row.reward[0]+.1f)entry.grant=a;
                assert(succ.size()+row.m<=succ.capacity());
                for(int b=0;b<row.m;b++)succ.push_back(row.succ[a][b]);
            }''')
s=s.replace('cerr<<"built "<<wall()<<endl;','cerr<<"built "<<wall()<<" transitions "<<succ.size()<<" capacity "<<succ.capacity()<<endl;')
s=s.replace('const Plan24&z=nodes[i];','const Latch&z=nodes[i];')
s=s.replace('int mx=0;float val=-1;','int mx=0;float val=-10;')
s=s.replace('const int*next=z.succ[a];','const int*next=succ.data()+z.head+a*z.m;')
s=s.replace('float q=z.reward[a]+gamma24*sum+(prior[i]==z.act[a]?2.0e-6f:0.f);','float q=z.sharedBonus+(a==z.grant?1.f:0.f)+gamma24*sum+(prior[i]==z.act[a]?2.e-6f:0.f);')
s=s.replace('    solve24();','    slot24=side24==0?11:15;solve24();')
s=s.replace("    clearBoard();prepare();","    tab.clear(); tab.shrink_to_fit(); seen.clear(); seen.shrink_to_fit(); clearBoard();prepare();")
Path("latch24.cpp").write_bytes(s.encode())

