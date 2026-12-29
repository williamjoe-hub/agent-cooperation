// Last H controlled decisions use a distinct finite-horizon value function.
// Keep only actions that differ substantially from the ergodic controller and
// are visited in forward stochastic play under that same last-H policy.
void deadline24(Edges24 &graph, int H, vector<unsigned char>&take) {
    int N=net24.size();
    if(!H)return;
    vector<float> v(N+1),w(N+1);
    take.resize(size_t(H+1)*N);
    for (int h=1;h<=H;h++) {
        auto*out=take.data()+size_t(h)*N;
        for(int j=0;j<N;j++){
            auto& u=net24[j];int a=u.best;
            if (a<0){w[j+1]=max(0.f,u.value+h*rate-.62f);out[j]=255;continue;}
            float best=-10,current=-11,bias=-10;
            for(int e=graph.start[j];e<graph.start[j+1];e++){
                auto&m=graph.steps[e];auto*p=u.p;auto*i=m.child;
                float r=p[0]*v[i[0]]+p[1]*v[i[1]]+p[2]*v[i[2]]+p[3]*v[i[3]]+p[4]*v[i[4]]+p[5]*v[i[5]];
                r+=m.immediate;
                if(m.lost>.00001f&&h>1)r+=max(0.f,(m.base-m.immediate)/discount+(rate*(h-1)-.34f)*m.lost);
                if(m.a==u.best)current=r;
                float tail=r+.0005f*(graph.qvalue(m,p,graph.values.data())-u.value);
                if(tail>bias){a=m.a;best=r;bias=tail;}
            }
            if (best>current+(.0007f+.000055f*h)){out[j]=a;w[j+1]=best;}
            else {out[j]=u.best;w[j+1]=current;}
        }
        w.swap(v);
    }
}
void exception24(vector<Choice24>&out, const vector<unsigned char>&take, int H) {
    if(!H)return;
    int N=net24.size();
    vector<U> visits;
    vector<uint64_t> prefix(N);
    uint64_t total=0;
    for(int j=0;j<N;j++)prefix[j]=(total+=net24[j].vis+net24[j].demo);
    int changes=0,complete=0,delivered=0;
    for(int e=0;e<56500;e++){
        int i=init24[gen()%init24.size()];
        int start=400;
        if(e%3){
            i=int(upper_bound(prefix.begin(),prefix.end(),gen()%total)-prefix.begin());
            start=H+(gen()%21);
        }
        int r=0;
        for(int h=start;h&&i>=0;--h){
            auto&u=net24[i];
            if(u.best==-1)break;
            int a=h>H?u.best:int(take[size_t(h)*N+i]);
            if(a>=6)break;
            if(a!=u.best){visits.push_back((U(h)<<58)|askey(u.z));changes++;}
            int b=pick24(u.p);State z=u.z;r+=dyn(z,a,b);
            i=find24(z);
            if(h==1&&start==400){complete++;delivered+=r;}
        }
    }
    sort(visits.begin(),visits.end());int extras=0;
    for(size_t l=0;l<visits.size();){
        size_t r=l+1;
        while(r<visits.size()&&visits[r]==visits[l])r++;
        U mark=visits[l],key=mark&((U(1)<<58)-1);
        int h=mark>>58;
        int j=int(H24[slot24(key)])-1;assert(j>=0);
        int a=int(take[size_t(h)*N+j]);
        out.push_back({mark,(uint32_t)a,uint32_t(r-l)});extras++;l=r;
    }
    cout<<"end states "<<extras<<" changed "<<changes<<" complete "<<complete<<" mean "<<1.*delivered/max(1,complete)<<endl;
}

