// Re-estimate transition probabilities under states visited by the best response.
// Includes teammate bias from having arrived with a particular orientation even though
// the Bellman graph combines some equivalent orientations.
#include "twins30.cpp"
namespace Flow30 {
inline int key(const World& z,int i,int side){
    int a=Duo::rooms[side].id[z.hand[i]][z.pose[i]];
    int b=Duo::rooms[1-side].id[z.hand[1-i]][z.pose[1-i]];
    assert(a>=0&&b>=0);
    int p=Duo::encode(z.stage[0])*23+Duo::encode(z.stage[1]);
    return Duo::flat(side,p,a,b);
}
inline int stage(int remain,const int*bound,int count){
    int at=count-1;
    while(at>0&&2*remain<bound[at]+bound[at-1])--at;
    return at;
}
}
PUBLIC int reflow30(int roleSide,int seed,int size,int nslots,const int*init,const B*act,const int*bound,int count,
                    float*evidence,float randact,float temp,int*result){
    n=1;
    mt19937 engine(seed);
    uniform_real_distribution<float> draw(0.,1.);
    for(int b=0;b<size;b++){
        const auto line=init+b*4;
        int i=line[0],j=1-i,other=line[1];
        reset24(line+2);
        int orders=0;
        float rate=temp*(.89f+.22f*draw(engine));
        for(int t=0;t<400;t++){
            World&z=all[0];
            int idx=Flow30::key(z,i,roleSide);
            if(idx<0||idx>=nslots)return -1;
            int phase=Flow30::stage(400-t,bound,count);
            B a=act[(i*count+phase)*nslots+idx];
            if(draw(engine)<randact)a=engine()%5;
            auto d=peers[other].sample(z,t,rate,j,draw(engine));
            if(t>=3&&t<=360)evidence[6*idx+d]+=1.f;
            B moves[2],evt[2][NF];
            moves[i]=a;moves[j]=d;
            move24(moves,evt[0]);
            orders+=evt[0][5]+evt[1][5];
        }
        result[b]=orders;
    }
    return size;
}
PUBLIC int watch30(int bsz,int nslots,int count,const int*bound,const B*act,
                const int*cfg,const int16_t*trace,const float*draws,int*out){
    int miss=0;
    n=1;
    for(int b=0;b<bsz;b++){
        const auto u=cfg+4*b;
        int i=u[0],j=1-i,peer=u[1],start=u[2],side=u[3];
        const auto x=trace+24*400*b;
        int init[2];init[i]=x[0];init[j]=x[1];reset24(init);
        int orders=0,barren=0,stuck=0,fric=0,intervention=0;
        for(int t=0;t<400;t++){
            auto& z=all[0];
            auto row=x+24*t;
            if(t<start&& (row[0]!=z.pose[i]||row[1]!=z.pose[j]))return -1;
            int m=peers[peer].sample(z,t,1.f,j,draws[400*b+t]);
            int a=row[6];
            if(t<start){miss+=m!=row[7];m=row[7];}
            else{
                int idx=Flow30::key(z,i,side);
                int h=Flow30::stage(400-t,bound,count);
                a=act[(i*count+h)*nslots+idx];
                intervention+=a!=row[6];
            }
            B moves[2],evt[2][NF];moves[i]=a;moves[j]=m;
            move24(moves,evt[0]);
            orders+=evt[0][5]+evt[1][5];
            if(evt[0][2]||evt[1][2]||evt[0][4]||evt[1][4]||evt[0][5]||evt[1][5])barren=0;
            else ++barren;
            stuck=max(stuck,barren);fric+=barren>24;
        }
        out[b*4]=orders;out[b*4+1]=stuck;out[b*4+2]=fric;out[b*4+3]=intervention;
    }
    return miss;
}

