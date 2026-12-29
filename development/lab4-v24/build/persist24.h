// Offline policy iteration for partners with a fixed latent policy per episode.
// State-dependent posterior weights are estimated from complete recurrent rollouts.
// Critic residuals are measured against the mixed-policy value function.
constexpr int COHORT = 8;
struct Distribution24 {
    unsigned char p[COHORT][6];
};
vector<Distribution24> members24;
void saveDis24(int member, const float *prob,Distribution24&row){
    int s=0;float c=0.f;
    for (int b=0;b<6;b++){
        c+=prob[b];
        int end=b==5?255:max(s,min(255,int(255.f*c+.5f)));
        row.p[member][b]=end-s;s=end;
    }
}
int sampleDis24(const unsigned char*p){
    int r=gen()%255;
    for(int i=0;i<5;i++){
        if(r<p[i])return i;
        r-=p[i];
    }
    return 5;
}
float theta24,blend24,shrink24,idle24;
int sweeps24;

