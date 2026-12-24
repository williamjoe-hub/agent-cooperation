// Exponentially decayed evidence for this partner's current role and route.
    int obs=0,rest=0,clash=0,since=0,overdue=0;
    float evidence[10]={},rates[10]={},motion[6]={};
    void observe(const State&o,const State&z,int a){
        obs++;
        int q=o.s[1],u=z.s[1],x=o.h[1],y=z.h[1];
        bool same=q/4==u/4,change=x!=y;
        rest=o.p[0]==z.p[0]&&o.p[1]==z.p[1]?rest+1:0;
        bool jam=nxt[o.s[0]][a]!=z.s[0];
        clash=jam?clash+1:0;
        int done=(change&&x!=1&&o.items==z.items);
        since=done?0:since+1;
        overdue=min(z.p[0],z.p[1])==0?overdue+1:0;
        int evt[10]={same,change,x==1&&y==3,x==1&&y==5,done&&x==3,x==5&&y==9,x==9&&y==1,change&&o.items!=z.items,jam,o.h[0]!=z.h[0]};
        for(int l=0;l<10;l++)rates[l]=.975f*rates[l]+evt[l];
        int b=change?5:u==q?4:u%4;
        for(int l=0;l<6;l++)motion[l]=.7f*motion[l]+(l==b);
        int keys[5]={oReach[q],bReach[q],xReach[q],pots[0],pots[np-1]};
        for(int l=0;l<5;l++){
            int f=keys[l];
            bool closer=reach[f][q]>reach[f][u];
            bool match=firstStep[f][q]==b;
            evidence[l]=change?0.f:.6f*evidence[l]+(closer?1.f:same?0.f:-1.f);
            evidence[l+5]=change?0.f:.65f*evidence[l+5]+(match?1.f:0.f);
        }
    }

