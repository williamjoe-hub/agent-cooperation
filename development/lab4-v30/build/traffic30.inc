// Look ahead along both independently reachable shortest paths. A conflict can
// occur several moves before the first station is reached, especially in a door.
    struct Window30 {
        int cell[8];
        Window30(int s,int site) {
            cell[0]=s/4;
            for(int t=1;t<=7;t++){
                Route r=paths(s)[site];
                if(r.d<=1) {for(;t<=7;t++)cell[t]=s/4;break;}
                s=adj[s][r.first];
                cell[t]=s/4;
            }
        }
    };
    int traffic30(const World&z,int i,int t,float*x,float*h,int n){
        int j=1-i,s=z.pose[i],q=z.pose[j],hand=z.hand[i],mate=z.hand[j];
        int site[]={food[0],dish[0],design[0],design[1],pass[0]};
        auto mine=paths(s);auto hers=paths(q);
        Window30 A[]={Window30(s,site[0]),Window30(s,site[1]),Window30(s,site[2]),Window30(s,site[3]),Window30(s,site[4])};
        Window30 B[]={Window30(q,site[0]),Window30(q,site[1]),Window30(q,site[2]),Window30(q,site[3]),Window30(q,site[4])};
        for(int u=0;u<2;u++){
            int p=design[u],left=z.stage[u],rest=z.stage[1-u],k=u+2;
            for(int a:{0,1,k,4})for(int b:{0,1,k,5-k,4}){
                int elapsed=8,closest=8,share=0,other=0;
                for(int v=1;v<=7;v++){
                    int r=A[a].cell[v],y=B[b].cell[v],r0=A[a].cell[v-1],y0=B[b].cell[v-1];
                    if(r==y||(r0==y&&r==y0))elapsed=min(elapsed,v);
                    if(r==y0||y==r0)closest=min(closest,v);
                    if(r==q/4)share=1;
                    if(y==s/4)other=1;
                }
                x[n++]=(8-elapsed)*.15f;
                x[n++]=(8-closest)*.14f;
                x[n++]=share;x[n++]=other;
            }
            int d=mine[p].d,r=hers[p].d;
            int a=mine[dish[0]].d+paths(mine[dish[0]].end)[p].d;
            int b=hers[dish[0]].d+paths(hers[dish[0]].end)[p].d;
            int f=mine[food[0]].d+paths(mine[food[0]].end)[p].d;
            int g=hers[food[0]].d+paths(hers[food[0]].end)[p].d;
            int take=max(left<=20?left+1:0,mate==5?r:b);
            int put=mate==3?r:g;
            int wait=left<=20?take-d:put+20-d;
            bool prefill=hand==3&&left<=20&&mate!=3&&wait<=9;
            bool preplate=hand==5&&left==21&&mate==3&&put<=d+4;
            auto gap=[&](int v){x[n++]=clamp(v,-12,12)*.118f;};
            gap(a-r);gap(f-r);gap(b-d);gap(g-d);gap(a-put-20);gap(f-take);
            gap(take-d);gap(put-d);gap(wait);gap(wait-4);
            x[n++]=prefill;x[n++]=preplate;
            x[n++]=prefill&&rest<=20;x[n++]=preplate&&rest>20;
            x[n++]=mate==5&&left<=20&&r<=left+2;
            x[n++]=mate==3&&left==21&&r<=3;
            if(prefill||preplate)
                h[3+u]=.64f-.145f*d-.116f*max(0,wait)-(mate!=5&&prefill?1.38f:0.f)-(rest<=20&&preplate?1.2f:0.f);
        }
        return n;
    }
    int action(const World&z,int i,int t,int op,int span) {
        if(op==3||op==4){
            int p=op-3,timer=z.stage[p],mine=z.hand[i];
            if((mine==3&&timer<=20)||(mine==5&&timer>20)){
                int a=step25(z.pose[i],z.pose[1-i],design[p],memo.blocked,memo.jam,memo.still[1]);
                return a==5?4:a;
            }
        }
        return Seer::action(z,i,t,op,span);
    }

