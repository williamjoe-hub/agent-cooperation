int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    string name=argv[1];mode21=atoi(argv[2]);capacity=atoi(argv[3]);forced=atoi(argv[4]);maxItems=atoi(argv[5]);
    float expected=atof(argv[6]);gamma21=atof(argv[7]);bonus21=atof(argv[8]);int width=atoi(argv[9]);
    int count;cin>>count;clearBoard();prepare();cin>>peers;for(int j=0;j<peers;j++)bank[j].load(cin);
    if(mode21==2)readpg(name+".pg");
    if(mode21==3){ifstream f(name+".nn",ios::binary);f.read((char*)actors,sizeof actors);assert(f.good());}
    gen.seed(51129+mode21);
    for(int c:floor_){
        int f=-1;
        for(int j=4*c;j<4*c+4;j++){
            if(board[mate[j]]==1){if(f<0)f=j;reduce21[j]=f;}
            else reduce21[j]=j;
        }
    }
    net.reserve(capacity+2);inv.reserve(capacity+2);
    vector<int> startids,anchors;
    for(auto[p,q]:starts)startids.push_back(include21(State{0,{uint16_t(p),uint16_t(q)},{1,1},{23,23}}));
    ifstream demo(name+".demo",ios::binary);
    Datum d;while(demo.read((char*)&d,sizeof d)){
        int j=include21(unpack21(d.key));
        if(j>=0){net[j].count++;if(d.t%24==0)anchors.push_back(j);}
    }
    for(int k=0;k<4;k++)search21(startids[(k*29+9)%startids.size()],width,400);
    int base=net.size();int passes=3;
    for(int pass=0;pass<passes;pass++){
        widen21(base+(capacity-base)*(pass+1)/passes);
        cost21=expected/400.f;
        solve21(pass==0?82:pass==passes-1?90:56);
        int count=0,score=0,miss=0;
        for(int j=0;j<1500;j++){
            int i=(j%5==0&&anchors.size())?anchors[gen()%anchors.size()]:startids[gen()%startids.size()];
            State z=net[i].z;
            for(int t=0;t<400;t++){
                if(i<0||net[i].act<0){miss++;break;}
                int a=net[i].act;auto&e=net[i];e.live++;
                int b=0;float r=randf();
                while(b<5&&r>e.prob[b]){r-=e.prob[b];b++;}
                score+=dyn(z,a,b);count++;i=include21(z);
                if(i>=0&&net[i].act<0)net[i].live+=5;
            }
        }
        cout<<"pass "<<pass<<" n "<<net.size()<<" miss "<<miss<<" rate "<<400.f*score/max(1,count)<<endl;
    }
    deadline(name,startids,anchors);
}
