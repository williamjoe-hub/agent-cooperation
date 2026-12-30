// Hand-off decisions, including the option to move to a counter in advance.
// Only interaction events, path distances and the public item inventory are observed.
namespace jun{
using namespace pier;
constexpr int Q=64,NFIELDS=896,STRIDE=1040;
CF float capping(int x){return max(-1.5f,min(1.5f,x*.124f));}
CF void describe(const int*g,Scene&z,float*x,float*h,int*dest){
    for(int a=0;a<896;a++)x[a]=0.f;
    for(int a=0;a<16;a++){h[a]=-80.f;dest[a]=-1;}
    for(int a=16;a<1040;a++)h[a]=0.f;
    int n=g[348],s=z.p[0],q=z.p[1],u=z.h[0],v=z.h[1];
    int f=g[1],b=g[2],g1=g[3],g2=g[4],goal=g[5];
    bool supply=dist(g,s,f)<90;
    int source=supply?s:q,receiver=supply?q:s;
    int sh=supply?u:v,rh=supply?v:u;
    int eta=400-z.t;
    int low=min(z.timer[0],z.timer[1]),high=max(z.timer[0],z.timer[1]);
    int need=z.want(0)+z.want(1),busy=z.active(0)+z.active(1);
    int onions=0,dishes=0,empty=0,soup=0;
    for(int j=0;j<n;j++){
        int item=z.stock[g[349+j]];onions+=item==3;dishes+=item==5;empty+=item==0;soup+=item==9;
    }
    int available=onions+(rh==3)+(sh==3),plates=dishes+(rh==5)+(sh==5);
    int missing=need-available;
    int close=min(z.want(0)?z.want(0):4,z.want(1)?z.want(1):4);
    int suggest=busy+(close<=available);
    int urge=low<=13&&plates==0;
    int om=dist(g,source,f),bm=dist(g,source,b);
    if(g[356])om=min(om,dist(g,source,g[356]));
    int head=0;
    x[0]=supply;x[1]=z.role;x[2]=z.t*.0025f;x[3]=norm(eta);
    x[4]=eta<28;x[5]=eta<46;x[6]=eta<60;x[7]=eta<91;
    x[8+index(u)]=1;x[12+index(v)]=1;
    x[16]=n*.15f;x[17]=onions*.34f;x[18]=dishes*.46f;x[19]=empty*.16f;
    x[20]=available*.23f;x[21]=plates*.45f;x[22]=busy*.5f;x[23]=need*.18f;
    x[24]=capping(missing);x[25]=close*.25f;x[26]=suggest*.45f;x[27]=urge;
    x[28]=norm(om);x[29]=norm(bm);x[30]=norm(dist(g,receiver,goal));x[31]=soup>0;
    for(int a=0;a<2;a++){
        int c=g[3+a],t=z.timer[a],d=dist(g,receiver,c);
        float*r=x+32+24*a;
        r[0]=norm(d);r[1]=norm(after(g,receiver,c,goal));r[2]=norm(t);r[3]=capping(t+1-d);
        r[4]=t>20;r[5]=t==0;r[6]=t<=d;r[7]=t==low;
        r[8]=z.pots[!supply][a]*.045f;r[9]=z.pots[!supply][a+2]*.10f;
        r[10]=t<=20&&t+1<=d;r[11]=capping(eta-d-after(g,receiver,c,goal));
        r[12+min(11,t<=20?t/3:t-13)]=1;
    }
    for(int j=0;j<2;j++){
        float*r=x+80+40*j;
        r[0]=norm(z.hold[j]);r[1]=norm(z.still[j]);r[2]=norm(z.quiet[j]);r[3]=norm(z.back[j]);
        for(int a=0;a<8;a++){
            r[4+a]=min(1.5f,z.count[j][a]*.052f);
            r[12+a]=min(1.5f,(z.t-z.since[j][a])*.04f);
            r[20+a]=z.recent[j][0]==a+1;r[28+a]=z.recent[j][1]==a+1;
        }
        r[36]=z.still[j]>=6;r[37]=z.hold[j]>=14;r[38]=z.quiet[j]>=28;r[39]=z.hold[j]>=47;
    }
    for(int j=0;j<n;j++){
        int c=g[349+j],item=z.stock[c];
        int d=dist(g,s,c),e=dist(g,q,c),a=supply?d:e,r=supply?e:d;
        int food=after(g,source,c,f),bowl=after(g,source,c,b);
        if(g[356])food=min(food,after(g,source,c,g[356]));
        int p=after(g,receiver,c,g1),l=after(g,receiver,c,g2);
        int cost=onions;
        float*features=h+16+j*64;
        features[0]=1;features[1]=norm(d);features[2]=norm(e);features[3]=capping(d-e);
        features[4]=j*.164f;features[5]=d==1;features[6]=e==1;features[7]=d<=2;
        features[8]=norm(food);features[9]=norm(bowl);features[10]=norm(p);features[11]=norm(l);
        features[12]=capping(r+p-z.timer[0]);features[13]=capping(r+l-z.timer[1]);
        features[14]=norm(after(g,receiver,c,goal));features[15]=norm(r);
        features[16]=item==0;features[17]=item==3;features[18]=item==5;features[19]=item==9;
        features[20]=z.place[0]==c;features[21]=z.place[1]==c;features[22]=z.motion[j]*.11f;
        features[23]=min(1.5f,z.visit[j]*3.f/(z.t+8.f));
        features[24]=head>0;features[25]=capping(r-a);
        features[26]=item==0?0.f:min(1.5f,(z.t-z.arrival[j])*.053f);
        features[27]=v==1;features[28]=v==3;features[29]=v==5;features[30]=v==9;
        features[31]=supply;
        for(int h1=0;h1<4;h1++){
            features[32+h1]=min(1.5f,z.use[j][h1]*.17f);
            features[36+h1]=min(1.5f,(z.t-z.when[j][h1])*.04f);
        }
        int meal=500,put=500;
        for(int a0=0;a0<2;a0++){
            int dn=a0?l:p,t=z.timer[a0],walk0=r+dn;
            int finish=max(walk0,t+1)+after(g,end(walk(g,receiver,c)),g[3+a0],goal);
            if(t<=20)meal=min(meal,finish);else put=min(put,walk0);
            features[40+4*a0]=t<=20;
            features[41+4*a0]=capping(walk0-dist(g,receiver,g[3+a0]));
            features[42+4*a0]=capping(eta-finish);
            features[43+4*a0]=norm(max(0,t+1-walk0));
        }
        features[48]=norm(put);features[49]=norm(meal);
        features[50]=busy>0;features[51]=dishes>0;features[52]=plates>0;
        features[53]=norm(a+food);features[54]=norm(a+bowl);
        features[55]=norm(r+min(p,l));features[56]=u==1;features[57]=u==3;features[58]=u==5;
        features[59]=d==e;features[60]=d<=e;features[61]=z.dry>22;features[62]=z.stagnant>4;
        features[63]=z.t<22;
        for(int k=0;k<64;k++)x[160+64*j+k]=features[k];
        dest[j]=c;
        if(supply){
            if(u!=1&&item==0){
                int travel=u==5?min(22,meal):min(20,put);
                h[j]=.9f-.14f*d-.054f*travel-.065f*food;
            }else if(u==1&&item!=0&&(empty==0||dishes>=2||z.dry>26)){
                h[j]=(empty? -2.7f:-.4f)-.19f*d-.7f*(c==z.place[0]);
            }
        }else if(u==1){
            if(item==9)h[j]=3.f-.2f*d;
            if(item==3&&need)h[j]=.74f-.194f*put-.65f*urge;
            if(item==5&&busy)h[j]=1.05f-.136f*meal+.57f*(low<=7);
            if(item==0&&(v==3||v==5)){
                h[j]=-1.4f-.14f*d-.27f*e+(e<=2?.75f:0);
            }
        }else if(item==0&&u!=9){
            h[j]=(u==5&&!busy||u==3&&busy==2?-.65f:-3.1f)-.14f*d;
        }
        if(item!=0)head++;
    }
    dest[7]=f;dest[8]=b;dest[9]=g1;dest[10]=g2;dest[11]=goal;
    if(g[356])dest[14]=g[356];
    int drop=200,pick=200;
    for(int c=0;c<g[10];c++)if(type(g,c)==6&&!g[100+c]){
        int d=dist(g,s,c);
        if(d>=90)continue;
        int item=z.stock[c];
        if(item&&u==1&&((!supply&&(item==9||(item==5&&busy)||(item==3&&need)))||(supply&&empty&&item!=9))){
            int a=d+(c==z.place[0]?4:0);
            if(a<pick){pick=a;dest[15]=c;}
        }else if(!item&&u!=1&&u!=9){
            if(d<drop){drop=d;dest[12]=c;}
        }
    }
    if(supply&&u==1){
        float want=(missing>0?.6f:-.35f)+min(0,2-onions)*.46f-(urge?1.f:0.f);
        h[7]=want-.095f*dist(g,source,f);
        if(g[356])h[14]=want-.095f*dist(g,source,g[356]);
        h[8]=(suggest>plates?.9f:-1.7f)+.56f*urge-.09f*bm-.7f*dishes;
        if(plates>=2)h[8]-=3.f;
    }else if(!supply){
        for(int j=0;j<2;j++){
            int d=dist(g,s,g[3+j]),r=z.timer[j],finish=after(g,s,g[3+j],goal);
            if(u==3&&r>20)h[9+j]=1.1f-.155f*d-.56f*(r-21)-.08f*finish;
            if(u==5&&r<=20)h[9+j]=2.3f-.13f*(max(d,r+1)+finish);
        }
        if(u==9)h[11]=3.5f;
    }
    if(dest[12]>=0)h[12]=(!empty||(!supply&&((u==3&&!need)||(u==5&&!busy)))?-.8f:-3.7f)-.14f*drop;
    if(dest[15]>=0)h[15]=(supply?-.7f:.1f)-.18f*pick;
    h[13]=u==9?-8.f:!supply&&u==1?-.99f:-2.95f;
    for(int a=7;a<16;a++){
        float*r=h+16+a*64;
        int c=dest[a];
        r[0]=1;r[1]=norm(c>=0?dist(g,s,c):0);r[2]=supply;
        r[3]=u==1;r[4]=u==3;r[5]=u==5;r[6]=u==9;
        r[8+a]=1;r[24]=busy*.5f;r[25]=urge;r[26]=available*.2f;r[27]=plates*.5f;
    }
    x[608]=norm(z.dry);x[609]=norm(z.stagnant);x[610]=empty==0;
    x[611]=onions==0;x[612]=dishes==0;x[613]=missing>0;x[614]=low<=7;x[615]=norm(drop);
    for(int a=0;a<16;a++){
        int c=dest[a];float*r=x+624+a*12;
        r[0]=h[a]>-40;r[1]=max(-1.f,h[a]*.4f);
        if(c<0)continue;
        int d=dist(g,s,c);r[2]=norm(d);r[3]=d==1;r[4]=d<=3;
        r[5]=c==z.place[0];r[6]=c==z.place[1];
        r[7]=z.stock[c]==3;r[8]=z.stock[c]==5;r[9]=z.stock[c]==9;
        r[10]=c==g1;r[11]=c==g2;
    }
    for(int a=0;a<6;a++)if(z.actionLog[a]>0)x[816+a*10+z.actionLog[a]-1]=1;
    x[876+q%4]=1;x[880+s%4]=1;
}
CF float evaluate(const float*y,const float*h,int a){
    float dot=0.f;
    const float*r=h+16+a*Q;
    for(int k=0;k<Q;k++)dot+=y[32+k]*r[k];
    return y[a]+h[a]+.22f*dot;
}
}

