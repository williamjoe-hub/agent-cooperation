// Predict short movement and task progress from the last visible interactions.
struct Look:Canto{
    int past[2]={-1,-1},turns[2]={};
    int blocked[2]={},lastgoal[2]={-1,-1},laps[2]={},taken[2][4]={};
    int due[2]={},clock[2]={},leg[2]={};
    float trend26[2][4]={},drift[2][5]={},speed[2]={},idle[2]={},express[2]={};
    void note(const World&x,const World&z,int i,int a,int t){
        Canto::note(x,z,i,a,t);
        for(int r=0;r<2;r++){
            int j=i^r,s=x.pose[j],q=z.pose[j],h=x.hand[j],u=z.hand[j],c=s/4+offset[s%4];
            int b=h==1?0:h==3?1:h==5?2:3;
            bool change=(h!=u);
            bool moved=(s/4!=q/4);
            bool hit=!moved&&adj[s][q%4]/4==z.pose[j^1]/4;
            bool back=moved&&past[r]==q/4;
            if(moved)past[r]=s/4;
            turns[r]=back?min(15,turns[r]+4):max(0,turns[r]-1);
            blocked[r]=hit?min(12,blocked[r]+3):max(0,blocked[r]-1);
            idle[r]=.91f*idle[r]+.09f*(!moved&&!change);
            speed[r]=.94f*speed[r]+.06f*moved;
            express[r]=.86f*express[r]+.14f*(change||(moved&&s%4==q%4));
            for(int n=0;n<5;n++){
                int diff=closest[s][n]-closest[q][n];
                drift[r][n]=change?0.f:.72f*drift[r][n]+max(-1,min(1,diff));
            }
            leg[r]++;clock[r]++;
            for(int n=0;n<4;n++)trend26[r][n]*=.958f;
            if(change){
                taken[r][b]++;lastgoal[r]=c;
                if(board[c]==8||board[c]==7){trend26[r][b]+=1;clock[r]=0;}
                else if(board[c]==2)trend26[r][0]+=1;
                leg[r]=0;
            }
            if(h==9&&u==1&&board[c]==7){
                laps[r]=t-due[r];due[r]=t;
            }
        }
    }
    int features(const World&z,int i,int t,float*f,float*h){
        int d=Canto::features(z,i,t,f,h);
        assert(d<=CORE_IN);
        fill(f+d,f+CORE_IN,0.f);
        int used=CORE_IN;
        auto add=[&](float x){f[used++]=x;};
        int j=1-i,s=z.pose[i],q=z.pose[j],hand=z.hand[i],mate=z.hand[j];
        int cold=0,hot=23,need=0;
        for(int l=0;l<n_pots;l++){int v=z.stage[l];hot=min(v,hot);cold=max(v,cold);need+=max(0,v-20);}
        auto p=paths(s),r=paths(q);
        int pathcell[2][7];int loc[2]={s,q};int dest[2]={-1,-1};
        float prob[2][5]={};
        for(int w=0;w<2;w++){
            int y=loc[w],b=z.hand[i^w],other=z.hand[1-(i^w)];
            int sites[]={near25(y,food,nfood),near25(y,dish,ndish),near25(y,pass,npass),design[0],n_pots==2?design[1]:-1};
            float top=-1e7f,mass=0;
            auto rt=paths(y);
            for(int n=0;n<5;n++){
                int c=sites[n];if(c<0||rt[c].d>=90)continue;
                int l=n>=3?z.stage[n-3]:23;
                bool eligible=b==1?n<=1:b==9?n==2:b==3?n>=3&&l>20:n>=3&&l<=20;
                if(!eligible)continue;
                float prior=n==1?hot>20?-3.f:other==5?-2.f:hot<=7?2.5f:.6f:
                            n==0?!need?-2.8f:need==1&&other==3?-1.5f:.65f:
                            n>=3?b==3?-.58f*(l-21):-.14f*l:0.f;
                float score=prior+.88f*drift[w][n]-.34f*rt[c].d+.45f*(rt[c].first==y%4);
                float v=expf(score);prob[w][n]=v;mass+=v;
                if(score>top){top=score;dest[w]=c;}
            }
            for(int n=0;n<5;n++){
                float val=prob[w][n]/max(1.e-7f,mass);prob[w][n]=val;
                add(val);add(drift[w][n]*.3f);
            }
            add(turns[w]*.07f);add(blocked[w]*.08f);add(idle[w]);add(speed[w]);add(express[w]);
            add(min(45,clock[w])*.024f);add(clock[w]>=26);add(clock[w]>=54);add(min(30,leg[w])*.04f);
            add(min(80,t-due[w])*.013f);add(min(laps[w],85)*.013f);
            for(int l=0;l<4;l++){add(trend26[w][l]*.5f);add(taken[w][l]*11.f/(t+30.f));}
            pathcell[w][0]=y/4;
            for(int step=1;step<=6;step++){
                if(dest[w]>=0)y=adj[y][paths(y)[dest[w]].first];
                pathcell[w][step]=y/4;
            }
        }
        for(int a=0;a<12;a++){
            int c=target[a];
            if(c<0||p[c].d>=90||h[a]<-40){
                for(int m=0;m<10;m++)add(0);
                continue;
            }
            int u=s,cross=0,clash=0,edge=0;
            for(int l=1;l<=min(6,int(p[c].d));l++){
                int v=adj[u][paths(u)[c].first];
                bool meet=v/4==pathcell[1][l];
                bool head=v/4==pathcell[1][l-1]&&u/4==pathcell[1][l];
                clash+=meet||head;
                cross+=v/4==q/4;edge+=(meet||head||q/4==v/4)&&edgecount(v/4)<=2;
                u=v;
            }
            add(clash>0);add(min(3,clash)*.333f);add(cross>0);add(edge>0);
            add(c==dest[1]);add(c==dest[0]);add(p[c].d+2<r[c].d);add(c==lastgoal[1]);
            add(c==lastgoal[0]);add(h[a]*.2f);
        }
        for(int l=0;l<2;l++){
            if(l>=n_pots){for(int n=0;n<20;n++)add(0);continue;}
            int c=design[l],v=z.stage[l];
            for(int w=0;w<2;w++){
                int y=loc[w],b=z.hand[i^w];
                auto a0=paths(y);int dishcell=near25(y,dish,ndish),foodcell=near25(y,food,nfood);
                auto via=[&](int x){return x<0?99:a0[x].d+int(paths(a0[x].end)[c].d);};
                int getplate=b==5?a0[c].d:via(dishcell)+(b==1?0:3);
                int getfood=b==3?a0[c].d:via(foodcell)+(b==1?0:3);
                int finish=a0[c].d<90?closest[a0[c].end][2]:90;
                int dishDue=max(v+1,getplate)+finish;
                add(min(22,getplate)*.05f);add(min(22,getfood)*.05f);add(min(20,finish)*.06f);
                add(v<=20&&getplate<=v+1);add(v<=20&&v+5>=getplate);add(v<=20&&dishDue+t<=400);
                add(v<=20&&dishDue+t>=396);add(v==21&&getfood+20+finish+t<=400);
                add(v>20&&getfood+20+finish+t>400);
                add(v<=20?(max(-10,min(10,getplate-v-1))*.1f):0.f);
            }
        }
        add(t>=366);add(t>=376);add(t>=385);add(need<=1);add(need==1&&hand==3&&mate==3);
        add(hot<=20&&cold>20&&mate==5);add(dest[0]==dest[1]&&dest[0]>=0);
        add(memo.still[1]>18);add(clock[1]>clock[0]+25);add(clock[0]>clock[1]+25);
        for(int l=1;l<=6;l++)add(pathcell[0][l]==pathcell[1][l]);
        return used;
    }
};
