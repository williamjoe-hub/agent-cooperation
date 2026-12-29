// Compact heads and a pool of nondominated ready-time labels.
struct Side{U d,next;};
struct Slot{L key;U best,next;};
constexpr U CAP=1u<<22;
Slot table[CAP];
U used=0,freeList=0;
deque<Side> rest(1);
int here=0;
inline U encodeDom(Dom d){return U(d.r0)|(U(d.r1)<<10)|(U(d.sc)<<20);}
inline bool better(U a,U b){
    return (a>>20)>=(b>>20)&&(a&1023)<=(b&1023)&&(a&0xffc00)<=(b&0xffc00);
}
inline bool clears(U x,U y){
    return (x>>20)>=(y>>20)&&(x&1023)<=max(U(here),y&1023)&&(x&0xffc00)<=max(U(here<<10),y&0xffc00);
}
inline bool prune(L sign,Dom dom,bool put){
    U h=LH{}(sign)&(CAP-1);
    L k=sign+1;
    while(table[h].key!=k&&table[h].key)h=(h+1)&(CAP-1);
    auto& s=table[h];U d=encodeDom(dom);
    if(!s.key){
        if(put){s={k,d,0};used++;}
        return false;
    }
    if(better(s.best,d))return true;
    for(U i=s.next;i;i=rest[i].next)if(better(rest[i].d,d))return true;
    if(!put)return false;
    U *link=&s.next;
    while(*link){
        U n=*link;
        if(clears(d,rest[n].d)){
            *link=rest[n].next;rest[n].next=freeList;freeList=n;
        }else link=&rest[n].next;
    }
    if(!clears(d,s.best)){
        U n=freeList;
        if(n)freeList=rest[n].next;
        else{n=rest.size();rest.emplace_back();}
        rest[n]={s.best,s.next};s.next=n;
    }
    s.best=d;
    return false;
}
