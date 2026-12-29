// Local imitation-trained partners. Anchor navigation agrees with our demonstrations.
struct Map26{
    int dist[U][MAXF],first[U][MAXF],rack[MAXF],left[U],ring,separate;
    void collect(const World&z,int s,int r,int i,int t,float*f)const{
        int h=z.hand[i],g=z.hand[1-i],lo=z.stage[0],hi=lo;
        if(n_pots==2)lo=min(lo,z.stage[1]),hi=max(hi,z.stage[1]);
        int n=0;
        auto add=[&](float a){f[n++]=a;};
        add(i);add(left[s]);add(separate);add(ring);add(t>365);
        for(int v:{h,g})for(int a:{1,3,5,9})add(v==a);
        for(int j=0;j<2;j++){
            int p=j<n_pots?z.stage[j]:24;
            for(int a:{0,21,22,23})add(p==a);
            add(p<=20);add(min(20,p)/20.f);
        }
        int cnt=0,plates=0,dish=0,total=0;
        int pos[12];float value[12];fill(value,value+12,1e6f);fill(pos,pos+12,-1);
        for(int c=0;c<length;c++){
            int obj=board[c],it=z.stock[c],dist0=dist[s][c];
            if(it)total++,cnt+=it==3,plates+=it==5,dish+=it==9;
            if(dist0>=88)continue;
            auto pick=[&](int type,float v){if(v<value[type])value[type]=v,pos[type]=c;};
            if(obj==4)pick(0,dist0);else if(obj==6)pick(1,dist0);else if(obj==7)pick(2,dist0);
            if(obj==2){
                if(it)pick(it==3?3:it==5?4:5,dist0);
                else{pick(6,dist0);if(rack[c]>=0)pick(7,dist0+.9f*rack[c]);}
            }
            if(obj==8){
                int p=z.stage[pot[c]];
                if(p>20){pick(8,dist0);pick(9,dist0+(p-21)*5);}
                else{pick(10,max(dist0,p+1)+.12f*p);pick(11,dist0);}
            }
        }
        add(cnt/3.f);add(plates>0);add(dish>0);add(total/4.f);add(hi>20);add(lo<=20);
        for(int a=0;a<4;a++)add(adj[s][a]/4==r/4);
        for(int a=0;a<4;a++)add(adj[s][a]/4!=s/4);
        for(int a=0;a<4;a++)add(s%4==a);
        for(int j=0;j<12;j++){
            int c=pos[j];
            if(c<0){fill(f+n,f+n+9,0);n+=9;continue;}
            add(1);add(dist[s][c]/12.f);add(j>=10?lo/20.f:0.f);
            for(int a=0;a<6;a++)add(first[s][c]==a);
        }
        assert(n==151);
    }
} gym26;
struct Student26{
    float A[151][80],a[80],B[80][48],b[48],C[48][6],c[6],noise;
    int sample26(const World&z,int t,float temp,int i,float u)const{
        float x[151],l[80],m[48],r[6];
        gym26.collect(z,z.pose[i],z.pose[i^1],i,t,x);
        memcpy(l,a,sizeof l);memcpy(m,b,sizeof m);memcpy(r,c,sizeof r);
        for(int j=0;j<151;j++)if(x[j])for(int k=0;k<80;k++)l[k]+=A[j][k]*x[j];
        for(int j=0;j<80;j++)if(l[j]>0)for(int k=0;k<48;k++)m[k]+=B[j][k]*l[j];
        for(int j=0;j<48;j++)if(m[j]>0)for(int k=0;k<6;k++)r[k]+=C[j][k]*m[j];
        if(u<noise)return min(4,int(u*5.f/noise));
        u=(u-noise)/(1.f-noise);
        float best=*max_element(r,r+6),w=0;
        for(float &v:r)w+=expf((v-best)/temp),v=w;
        for(int j=0;j<6;j++)if(u*w<r[j])return j;
        return 5;
    }
};
static vector<Student26> courses;
PUBLIC void course26(int k,const float *p,const int*info){
    fill(gym26.rack,gym26.rack+MAXF,-1);
    for(int s=0;s<4*length;s++)for(int c=0;c<length;c++)gym26.dist[s][c]=*info++;
    for(int s=0;s<4*length;s++)for(int c=0;c<length;c++)gym26.first[s][c]=*info++;
    for(int c=0;c<length;c++)gym26.rack[c]=*info++;
    for(int s=0;s<4*length;s++)gym26.left[s]=*info++;
    gym26.ring=*info++;gym26.separate=*info++;
    courses.resize(k);
    if(k>0)memcpy(courses.data(),p,k*sizeof(Student26));
}
PUBLIC void learn26(const int *x,int i,int t,float*f){
    World z{};for(int j=0;j<2;j++)z.pose[j]=x[j],z.hand[j]=x[2+j],z.stage[j]=x[4+j];
    for(int c=0;c<length;c++)z.stock[c]=x[c+6];
    gym26.collect(z,z.pose[i],z.pose[i^1],i,t,f);
}
static int mixed26(int q,World&z,int t,float temp,int side,float u){
    return q<int(courses.size())?courses[q].sample26(z,t,temp,side,u):peers[q-int(courses.size())].sample(z,t,temp,side,u);
}
