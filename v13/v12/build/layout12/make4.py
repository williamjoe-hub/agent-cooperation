from inspect12 import *
s=(D/'bfs.cpp').read_text(encoding='utf-8-sig')
s=s.replace('int main(){','''
int value(State& z,int n){
 int x=n*46,hot=0;
 for(int i=0;i<2;i++){
    int t=z.p[i];
    if(t<=20){hot++;x+=30+(20-t)*3/8;}
    else x+=(23-t)*10;
 }
 for(int i=0;i<2;i++){
    int h=z.h[i],s=z.s[i];
    if(h==3)x+=9-min(8,nearP[s]);
    else if(h==5)x+=hot?max(0,4-nearP[s]): -4;
    else if(h==9)x+=46-nearX[s];
    else x-=min(nearO[s],hot?nearB[s]:nearO[s])/2;
 }
 for(int c:ctrs)if(itemAt(z,c))x+=(c==19||c==20)?5:3;
 return x;
}
int main(){''')
s=s.replace('int base=hist.size();int best=0;', 'int base=hist.size();int best=0,bound=-99;int slack=stoi(getenv("WIDTH"));')
s=s.replace('nxts.clear();','nxts.clear();int now=0;')
s=s.replace('State z=it.z;','State z=it.z;if(value(z,it.r)<bound-slack)continue;')
s=s.replace('int loc=hist.size();','int score=value(v,count);now=max(score,now);if(score<bound-slack)continue;int loc=hist.size();')
s=s.replace('cur.swap(nxts);','cur.swap(nxts);bound=now;')
s=s.replace('vector<uint32_t> hist(1);','deque<uint64_t> hist(1);')
s=s.replace('unsigned(it.history)','uint64_t(it.history)').replace('unsigned e=hist[p]','uint64_t e=hist[p]').replace('66000000','155000000')
s=s.replace('idx==4&&dir>0','idx==4&&dir>30')
(D/'four.cpp').write_text(s,encoding='utf8')

