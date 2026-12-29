from pathlib import Path
p=Path('front.cpp').read_text()
p=p.replace('void run(){',r'''
void compress(int t){
    if(hist.size()<8000000)return;
    vector<int> remap(hist.size(),-1);
    for(int i=t;i<=HORIZ;i++)for(auto &e:buckets[i])if(e.parent>=0)remap[e.parent]=0;
    for(int i=int(hist.size())-1;i>=0;i--)if(remap[i]>=0&&hist[i].parent>=0)remap[hist[i].parent]=0;
    int j=0;
    for(int i=0;i<int(hist.size());i++)if(remap[i]>=0){
        auto a=hist[i];if(a.parent>=0)a.parent=remap[a.parent];
        hist[j]=a;remap[i]=j++;
    }
    hist.resize(j);
    for(int i=t;i<=HORIZ;i++)for(auto &e:buckets[i])if(e.parent>=0)e.parent=remap[e.parent];
    cerr<<"compact "<<remap.size()<<" -> "<<j<<endl;
}
void run(){''')
p=p.replace('auto&v=buckets[t];','compress(t);auto&v=buckets[t];')
p=p.replace('if(mode>=10){',r'''if(mode>=20){
          if(h==1)return (mode&1)&&r==31;
          if(h==2)return (mode&2)||(sale?c%9<4:c%9>=4);
          if(h==3)return (mode&4)?(sale?c%9>=4:c%9>=4):r==31&&(sale?c==22:c==32);
       }
       if(mode>=10){''')
i=p.index('    const int patterns[][4]=')
j=p.index('    for(auto &ord:patterns)',i)
p=p[:i]+'''    int nPatterns=0;cin>>nPatterns;
    vector<array<int,4>>patterns(nPatterns);
    for(auto&ord:patterns)for(auto&v:ord)cin>>v;
'''+p[j:]
Path('gfront.cpp').write_text(p)

