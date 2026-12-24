    // Predict the routes of three rule styles using the visible pose, never the peer action.
    int prevStyle=style;
    State sim=z;style=0;
    for(int l=0;l<3;l++){
        int m=intent(sim); if(m<0)m=4;
        int cell=nxt[sim.s[1]][m]/4;
        for(int j=0;j<6;j++)put(j==m);
        for(int j=0;j<4;j++)put(nxt[s][j]/4==cell);
        dyn(sim,4,m);
    }
    style=prevStyle;
    for(int po: pots){
        put(reach[po][s]<reach[po][q]);put(reach[po][s]==reach[po][q]);
    }
    if(np==1){put(0);put(0);}
    // Relay over a wall only where it shortens onion travel.
    int mid=-1,best=9999,offset=0,tail=0;
    for(int f:counters){
        if(faces[f].size()<2||get(z.items,f)!=1)continue;
        for(int l=0;l<np;l++){
            int po=pots[l],ds=reach[f][s],dq=reach[f][q];
            int gain=reach[po][s]-ds-cost[f][po];
            if(gain<1||z.p[l]<=20)continue;
            int price=3*max(ds,dq)+2*ds+4*cost[f][po]+(z.p[l]-21)*4;
            if(price<best){best=price;mid=f;offset=gain;tail=cost[f][po];}
        }
    }
    for(int u=0;u<6;u++)put(mid>=0&&firstStep[mid][s]==u);
    put(mid>=0);put(mid>=0&&reach[mid][s]<=2);put(mid>=0&&reach[mid][q]<=5);
    put(mid<0?0:reach[mid][s]*.0625f); put(mid<0?0:reach[mid][q]*.0625f);
    put(offset*.125f);put(tail*.125f);put(on+(x1==3)>=need);
