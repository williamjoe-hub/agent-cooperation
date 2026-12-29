    for(int l=0;l<10;l++){put(r.rates[l]*(l==0?.05f:l==1||l==9?.15f:.3f));}
    for(float v:r.motion)put(.3f*v);
    for(float v:r.evidence)put(.35f*v);
    for(int v:{r.rest,r.since,r.overdue,r.clash})put(min(32,v)*.03125f);
    put(r.idle>=6);put(r.held>=14);put(r.since>=32);put(r.clash>0);
    int keys[5]={oReach[q],bReach[q],xReach[q],pots[0],pots[np-1]};
    for(int f:keys){
        int m=firstStep[f][q];int to=nxt[q][m]/4;
        put(to==s/4);put(m==5);
        for(int l=0;l<4;l++)put(nxt[s][l]/4==to);
    }

