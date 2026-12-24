#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main base_main
#include "search.cpp"
#undef main
#pragma GCC diagnostic pop

// Potential measured in units of useful labour. The two-chef cycle
// resets at the onion dispenser and includes a trip back after serving.
float farfill,finish,weight,drift;
float utility(const State&z){
    float v=0;
    int need=0,busy=0,eta=40;
    for(int j=0;j<np;j++){
        int t=z.p[j];
        float fill=cost[onions[0]][pots[j]]==nearP[faces[onions[0]][0]]?q.fill:farfill;
        if(t>20){need+=t-20;v+=(23-t)*fill;}
        else{busy++;eta=min(eta,t);v+=3*fill+(finish-3*fill)*(20-t)/20;}
    }
    int nOnion=0,nPlate=0;
    int dO[2]={nearO[z.s[0]],nearO[z.s[1]]};
    int dB[2]={nearB[z.s[0]],nearB[z.s[1]]};
    uint32_t items=z.items;
    while(items){
        int j=__builtin_ctz(items)/2;
        int c=ctrs[j],h=(items>>(2*j))&3;
        items &= ~(3u<<(j*2));
        if(h==1){++nOnion;v+=q.stock-.006f*gap[c];}
        else{++nPlate;v+=q.stock*.8f;}
        for(int i=0;i<2;i++){
            int &d=h==1?dO[i]:dB[i];
            d=min(d,reach[c][z.s[i]]);
        }
    }
    int heldP=(z.h[0]==5)+(z.h[1]==5);
    for(int i=0;i<2;i++){
        int s=z.s[i],h=z.h[i];
        if(h==9)v+=1-q.dist*(nearX[s]+drift*cost[goals[0]][onions[0]]);
        else if(h==3){
            nOnion++;
            float best=-100;
            for(int j=0;j<np;j++){
                int c=pots[j],t=z.p[j],d=reach[c][s];
                float fill=cost[onions[0]][c]==nearP[faces[onions[0]][0]]?q.fill:farfill;
                best=max(best,fill-q.dist*(d+drift*cost[c][onions[0]]+(t>20?0.f:weight*max(1,t+2-d))));
            }
            v+=best;
        }else if(h==5){
            nPlate++;
            int d=20;
            for(int j=0;j<np;j++)if(z.p[j]<=20){
                int p=reach[pots[j]][s];
                d=min(d,p+int(weight*max(0,z.p[j]+1-p)));
            }
            v+=q.carry-q.dist*d;
        }else{
            int d=dO[i];
            if(busy>heldP)d=min(d,dB[i]+eta/6);
            v-=q.dist*drift*d;
        }
    }
    v-=q.extra*max(0,nOnion-max(need,1));
    v-=q.extra*max(0,nPlate-busy);
    return v;
}
inline int variant_actions(const State&z,int i,int *as){
    int s=z.s[i],h=z.h[i],k=0,mask=0;
    auto goal=[&](int c){
        int d=reach[c][s];
        if(d==1){if(valid(z,i,c))mask|=32;}
        else for(int a=0;a<4;a++)if(reach[c][nxt[s][a]]<d)mask|=1<<a;
    };
    if(h==1){
        goal(onions[0]);
        if(z.p[0]<=20 || z.p[1]<=20)goal(plates[0]);
        if(z.items)for(int c:ctrs)if(itemAt(z,c))goal(c);
    }else if(h==3){
        for(int j=0;j<np;j++)if(z.p[j]>=21||z.p[j]<=8)goal(pots[j]);
        if(z.p[0]<=20||z.p[1]<=20)for(int c:ctrs)if(!itemAt(z,c)&&gap[c]<=3)goal(c);
    }else if(h==5){
        for(int j=0;j<np;j++)if(z.p[j]<=20)goal(pots[j]);
    }else goal(goals[0]);
    for(int a=0;a<6;a++)if(mask&(1<<a))as[k++]=a;
    as[k++]=4;return k;
}
void solve_door(int width,int horizon,int seed){
    int s0,s1;cin>>s0>>s1;
    cin>>q.fill>>q.cook>>q.carry>>q.stock>>q.dist>>q.noise>>q.area>>q.extra>>farfill>>finish>>weight>>drift;
    for(int v=0;v<=23;v++)potval[v]=v>20?(23-v)*q.fill:3*q.fill+q.cook*(20-v)/20;
    noise=seed+123;
    vector<Node> beam(1),buf;
    vector<vector<Link>> history;
    beam[0].z=State{0,{(uint16_t)s0,(uint16_t)s1},{1,1},{23,23}};
    buf.reserve(width*25);
    int total=0;
    for(int time=0;time<horizon;time++){
        buf.clear();
        for(int j=0;j<(int)beam.size();j++){
            const auto &par=beam[j];auto &z=par.z;
            int l[6],r[6],n=variant_actions(z,0,l),m=variant_actions(z,1,r);
            for(int i=0;i<n;i++)for(int b=0;b<m;b++){
                int a0=l[i],a1=r[b];
                int u=nxt[z.s[0]][a0]/4,w=nxt[z.s[1]][a1]/4;
                if(u==w || (u==z.s[1]/4 && w==z.s[0]/4))continue;
                Node child=par;
                child.reward+=advance(child.z,a0,a1);
                auto key=pack(child.z);
                auto &slot=tab[hash64(key)&(NH-1)];
                // Dominance at an identical physical state. A higher delivery
                // count always dominates an earlier low-return visit here.
                if(slot.id==key && slot.value>=child.reward)continue;
                slot={key,child.reward};
                child.from=j; child.acts=6*a0+a1;child.area+=child.reward;
                float h=utility(child.z);
                if(time>=horizon-22){
                    int soup=(child.z.h[0]==9)+(child.z.h[1]==9);
                    h=.55f*h+.26f*soup;
                }
                child.rank=child.reward+h+q.noise*rnd()+q.area*child.area;
                buf.push_back(child);
            }
        }
        total+=buf.size();
        if(buf.empty())break;
        if(buf.size()>(size_t)width){
            nth_element(buf.begin(),buf.begin()+width,buf.end(),[](const Node&a,const Node&b){return a.rank>b.rank;});
            buf.resize(width);
        }
        history.emplace_back();
        auto&links=history.back();links.reserve(buf.size());
        for(auto&n:buf)links.push_back({n.from,n.acts});
        beam.swap(buf);
    }
    int i=max_element(beam.begin(),beam.end(),[](const Node&a,const Node&b){
        return a.reward!=b.reward?a.reward<b.reward:a.area<b.area;})-beam.begin();
    cout<<beam[i].reward<<" "<<beam[i].area<<" "<<total<<" ";
    string path;
    for(int t=history.size()-1;t>=0;t--){
        auto a=history[t][i];i=a.from;
        path+=char('0'+a.acts%6);path+=char('0'+a.acts/6);
    }
    reverse(path.begin(),path.end());
    cout<<path<<endl;
}
int main(){
    setup();int width,horizon,seed;
    cin>>width>>horizon>>seed;solve_door(width,horizon,seed);
}
