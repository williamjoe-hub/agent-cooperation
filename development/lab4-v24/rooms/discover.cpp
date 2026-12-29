#include "flow.h"
using namespace flow;
struct EntryD{U key;int best=0;};
struct Track{U key;int parent;unsigned char a,b;};
struct Cursor{State z;int orders,area;float rank;Track back;};
constexpr int HSIZE=1<<22;
vector<EntryD> best;
vector<Track> searchpath(int width,int horizon,int idx,float bias){
    auto st=starts[idx];State initial{0,{uint16_t(st.first),uint16_t(st.second)},{1,1},{23,23}};
    vector<Cursor> paths{{initial,0,0,0,{0}}},next;
    vector<vector<Track>>links;
    best.assign(HSIZE,{});
    int maxorders=-1;
    for(int t=0;t<horizon;t++){
        next.clear();
        for(int p=0;p<(int)paths.size();p++){
            Cursor &cur=paths[p];State z=cur.z;
            float chance[6]={};mix(z,chance);
            int b=max_element(chance,chance+6)-chance;
            int a[6],n=options(z,a);
            for(int j=0;j<n;j++){
                Cursor v=cur;
                v.orders+=flow::advance(v.z,a[j],b);
                U key=encode(v.z);auto &slot=best[hash64(key)&(HSIZE-1)];
                if(slot.key==key&&slot.best>=v.orders)continue;
                slot={key,v.orders};
                v.area+=v.orders;
                v.rank=v.orders+potential(v.z)+v.area*bias;
                if(t+22>=horizon)v.rank=v.orders+.30f*potential(v.z)+v.area*bias;
                v.back={encode(z),p,(unsigned char)a[j],(unsigned char)b};
                next.push_back(v);
            }
        }
        if(next.empty())break;
        if((int)next.size()>width){
            nth_element(next.begin(),next.begin()+width,next.end(),[](auto &a,auto &b){return a.rank>b.rank;});
            next.resize(width);
        }
        links.emplace_back();links.back().reserve(next.size());
        for(auto&l:next)links.back().push_back(l.back);
        paths.swap(next);
    }
    int p=max_element(paths.begin(),paths.end(),[](auto&a,auto&b){
        if(a.orders!=b.orders)return a.orders<b.orders;
        if(a.area!=b.area)return a.area<b.area;
        return (a.rank) < (b.rank);
    })-paths.begin();
    cout<<" family "<<family<<" model "<<model<<" role "<<ownRole<<" start "<<idx<<" width "<<width<<" horizon "<<horizon<<" orders "<<paths[p].orders<<" area "<<paths[p].area;
    vector<Track>history;
    for(int t=int(links.size())-1;t>=0;t--){auto &j=links[t][p];p=j.parent;history.push_back(j);}
    reverse(history.begin(),history.end());
    cout<<" sales"; State z=initial;
    for(int t=0;t<history.size();t++){
        auto &j=history[t];assert(j.key==encode(z));
        if(flow::advance(z,j.a,j.b))cout<<" "<<t+1;
    }
    cout<<endl;
    return history;
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);assert(argc>=8);
    int fam=atoi(argv[2]),which=atoi(argv[3]),role=atoi(argv[4]),width=atoi(argv[5]),horizon=atoi(argv[6]),start=atoi(argv[7]);
    init(argv[1],fam,which,role);
    auto all=searchpath(width,horizon,start,argc>8?atof(argv[8]):.0004f);
    if(argc>9){
        ofstream out(argv[9],ios::binary);
        for(const Track &t:all){
            out.write((char*)&t,sizeof t);
        }
    }
}

