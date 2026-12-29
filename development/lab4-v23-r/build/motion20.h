// Action-based teammate, in contrast to the goal-selection network in peer19.
struct Motion {
    float a[151][80],b[80],c[80][48],d[48],e[48][6],f[6],temp,noise;
    void sample(const State&z,int role,float *out){
        int s=z.s[1],q=z.s[0],n=0,ct[4],mat[4],on=0,pl=0;
        float x[151]={};
        for(uint32_t it=z.items;it;it>>=8){ct[n]=it&127;mat[n++]=(it&128)?5:3;(it&128?pl:on)++;}
        int k=0;auto add=[&](float v){x[k++]=v;};
        add(role);add(0);add(0);add(isRing);add(0);
        for(int h:{z.h[1],z.h[0]})for(int v:{1,3,5,9})add(h==v);
        for(int j=0;j<2;++j){int p=j<np?z.p[j]:24;add(!p);add(p==21);add(p==22);add(p==23);add(p<=20);add(min(20,p)*.05f);}
        int lo=min(z.p[0],z.p[1]);
        add(on/3.f);add(pl>0);add(0);add(n*.25f);add(np==1 ? z.p[0]>20 : max(z.p[0],z.p[1])>20);add(lo<=20);
        for(int a=0;a<4;a++)add(nxt[s][a]/4==q/4);
        for(int a=0;a<4;a++)add(nxt[s][a]/4!=s/4);
        for(int a=0;a<4;a++)add(a==s%4);
        auto station=[&](int t,int wait=0){
            if(t<0){k+=9;return;}
            add(1);add(reach[t][s]/12.f);add(wait*.05f);
            int m=firstStep[t][s];assert(m>=0&&m<6);x[k+m]=1;k+=6;
        };
        station(oReach[s]);station(bReach[s]);station(xReach[s]);
        for(int h:{3,5,9}){
            int best=-1;
            for(int i=0;i<n;i++)if(mat[i]==h&&(best<0||reach[ct[i]][s]<reach[best][s]))best=ct[i];
            station(best);
        }
        int best=-1;
        for(int c:counters)if(get(z.items,c)==1&&(best<0||reach[c][s]<reach[best][s]))best=c;
        station(best);station(-1);
        for(int m=0;m<4;m++){
            int target=-1,low=99999;
            for(int j=0;j<np;j++){
                int p=z.p[j],c=pots[j],r=reach[c][s];
                if((m<2)!=(p>20))continue;
                int cost=(m==2?100*max(r,p+1)+12*p:m==1?r+5*(p-21):r);
                if(cost<low)low=cost,target=c;
            }
            station(target,m<2?0:lo);
        }
        assert(k==151);
        float h1[80],h2[48],y[6];memcpy(h1,b,sizeof b);memcpy(h2,d,sizeof d);memcpy(y,f,sizeof f);
        for(int i=0;i<151;i++)if(x[i])for(int j=0;j<80;j++)h1[j]+=x[i]*a[i][j];
        for(int i=0;i<80;i++)if(h1[i]>0)for(int j=0;j<48;j++)h2[j]+=h1[i]*c[i][j];
        for(int i=0;i<48;i++)if(h2[i]>0)for(int j=0;j<6;j++)y[j]+=h2[i]*e[i][j];
        float m=*max_element(y,y+6),sum=0;
        for(auto&v:y){v=expf((v-m)/temp);sum+=v;}
        for(int i=0;i<6;i++)out[i]+=(1-noise)*y[i]/sum+(i<5?noise*.2f:0);
    }
};
Motion actors[6];
