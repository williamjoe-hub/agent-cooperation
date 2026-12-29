// Bounds from a relaxed flow over the orientation-dependent service sites.
float goalPrice,fillPrice[2],timePrice[2],stockPrice[MAXC][4],post[MAXS][10];
void initPrice(){
    cin>>goalPrice;
    for(int j=0;j<np;j++)cin>>fillPrice[j];
    for(int j=0;j<np;j++)cin>>timePrice[j];
    for(int c:ctrs)for(int h=1;h<=3;h++)cin>>stockPrice[c][h];
    int n;cin>>n;
    for(int i=0;i<n;i++){
        int s,h;cin>>s>>h;cin>>post[s][h];
    }
    assert(n>0 && goalPrice>0 && cin.good());
}
float valuePrice(const Node24& n,int t){
    State z=n.z;
    float x=n.score*goalPrice;
    int o=1-n.i,done=0,d=n.eta;
    float before=post[z.s[o]][z.h[o]];
    // Value committed travel at its destination minus remaining time.
    if(d>0){
        z.s[o]=n.goal;
        int c=mate[n.goal];auto&h=z.h[o];
        switch(board[c]){
          case 4:h=3;break;
          case 6:h=5;break;
          case 7:x+=goalPrice;h=1;break;
          case 8:{
            int j=potAt(c);
            if(h==3){h=1;x+=fillPrice[j];}
            else{
                int p=z.p[j];if(p>20)p=0;
                h=9;x-=3*fillPrice[j]+timePrice[j]*(1.f-.05f*p);
                x-=prm.waiting*max(0,d-(int)reach[c][n.z.s[o]]);
            }
            break;
          }
          case 2:{
             int u=itemAt(z,c);
             if(h!=1){x+=stockPrice[c][h==3?1:h==5?2:3];h=1;}
             else if(u){x-=stockPrice[c][u];h=u==1?3:u==2?5:9;}
             break;
          }
        }
        x-=d;
    }
    for(int j=0;j<np;j++){
       int p=z.p[j];
       float y=p>20?(23-p)*fillPrice[j]:3*fillPrice[j]+timePrice[j]*(1.f-.05f*p);
       // Reward reaching the third ingredient in time to overlap service.
       y+=p<=20?prm.drop:0;
       if(stop-t<40&&p>20)y*=max(0.f,(stop-t-20)*.05f);
       x+=y;
    }
    for(int c:ctrs){
        int j=itemAt(z,c);
        if(j){
            x+=stockPrice[c][j]+(j==2?prm.plate:j==3?prm.hand:prm.bench);
        }
    }
    for(int j=0;j<=1;j++){
        int h=z.h[j];
        x+=post[z.s[j]][h]+(h==5?prm.plate*.8f:h==3?prm.bench*.5f:0);
    }
    if(d>0)x+=prm.adv*min(8,d);
    return (1.f-prm.skew)*x/goalPrice+prm.skew*potential24(n,t)+prm.ex*(noise24()-.5f)/goalPrice;
}

