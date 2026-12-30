"""Generate the option-level trainer, simulator and parity-test entry points."""
from pathlib import Path
b=Path(__file__).resolve().parent
def rd(n):return (b/n).read_text('utf8')
def write(n,s):(b/n).write_text(s,encoding='utf8',newline='\n')
def patch(s,pairs):
    for before,after in pairs:
        assert before in s,before
        s=s.replace(before,after)
    return s
g=rd('geocore29.hpp')
collect=g[g.index('PUBLIC int train29'):g.index('static Profile29 trial;')]
collect=patch(collect,[('train29(','trainShared29('),('const Net29*net','const Shared29*net'),('float*record','float*options,float*record'),('Profile29 self','Choice29 self'),('bias+NA*used','bias+NK*used'),('self.features(all[0],i,t,x,h);','float *offers=options+NK*NF29*used;self.offer(all[0],i,t,x,h,offers,anchor,1);'),('int opt=((prefix||fixed)?anchor:net)->choose(x,h,rand25(),evaluation||fixed||prefix);','int opt=prefix||fixed?int(max_element(h,h+18)-h):net->choose(x,h,offers,rand25(),evaluation,1.f);')])
kernel=rd('trial29.hpp')
replay=kernel[kernel.index('PUBLIC int trialReplay('):kernel.index('static Compare29 tempVerify;')]
replay=patch(replay,[('trialReplay','sharedReplay'),('const Correction*','const Shared29*'),('Compare29 actor;','int choice=-1,begin=0;Choice29 actor;'),('int u=t<start?row[6]:actor.next(z,i,t,net,cutoff,slope,stats);',r'''int u=row[6];
            if(t>=start){
                u=choice<0?-1:actor.action(z,i,t,choice,t-begin);
                if(u<0){
                    float x[NX29],h[NK],out[NK*NF29],vals[NK];
                    const auto &teachers=orbit29::committee;
                    actor.offer(z,i,t,x,h,out,teachers.team,teachers.n);
                    int ref=max_element(h,h+18)-h;
                    choice=net->choose(x,h,out,0,true,cutoff,vals);
                    if(vals[choice]<vals[ref]+slope)choice=ref;
                    begin=t;
                    stats[0]++;stats[1]+=choice!=ref;
                    u=actor.action(z,i,t,choice,0);if(u<0)u=4;
                }
            }'''),('actor.log(z,all[0],i,u,t+1);','actor.note(z,all[0],i,u,t+1);if(choice>=0&&actor.interrupt(z,all[0],i,u,t+1-begin,choice))choice=-1;'),('actor.opt','choice')])
check=r'''
static Choice29 unit29;
static int which29=-1,start29=0;
PUBLIC int menuCheck29(const int*buf,int i,int t,int last,const Shared29*net,float*x,float*h,float*options,float*values,int*flags){
    World z{};z.pose[0]=buf[0];z.pose[1]=buf[1];z.hand[0]=buf[2];z.hand[1]=buf[3];z.stage[0]=buf[4];z.stage[1]=buf[5];
    for(int c=0;c<length;c++)z.stock[c]=B(buf[6+c]);
    if(last<0){unit29=Choice29{};which29=-1;unit29.initialize(z,i);}
    else{
        auto y=all[0];
        unit29.note(y,z,i,last,t);
        if(which29>=0&&unit29.interrupt(y,z,i,last,t-start29,which29))which29=-1;
    }
    all[0]=z;
    int a=which29<0?-1:unit29.action(z,i,t,which29,t-start29);
    flags[0]=0;flags[1]=which29;
    if(a>=0)return a;
    auto &teachers=orbit29::committee;
    unit29.offer(z,i,t,x,h,options,teachers.team,teachers.n);
    which29=net->choose(x,h,options,0,true,1.f,values);
    start29=t;
    flags[0]=1;flags[1]=which29;
    a=unit29.action(z,i,t,which29,0);
    return a<0?4:a;
}
'''
write('menu29.hpp',rd('menu29.inc')+'\n'+collect+replay+check)

