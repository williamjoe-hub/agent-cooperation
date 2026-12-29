"""Compare learning movements with learning workstation choices on random maps."""
from train14 import *
def gen():
    x=(D/'cook14.h').read_text(encoding='utf-8-sig').replace('base[8];','base[16];int moves[14];')
    j=x.index('    int f0=mate[s];')
    k=x.index(' }\n};\ninline float shapeValue')
    x=x[:j]+"""    int f0=mate[s];
    for(int m=0;m<6;m++){moves[m]=m;base[m]=-3.4f;}
    base[4]=-2.8f;
    base[5]=-100;
    for(int m=0;m<4;m++){
        int v=nxt[s][m];
        if(v/4==q/4)base[m]=-6;
        if(v/4==s/4)base[m]=-100;
    }
    for(int l=0;l<8;l++){
        int f=target[l];
        int v=f>=0?firstStep[f][s]:4;
        float val=-100.f;
        if(f>=0){
            if(l==2&&x0==9)val=1;
            if(x0==1){
                if((l==0||l==5)&&(need||x1==5))
                    val=(need?0:-1.2f)+(l==5?.2f:0);
                if((l==1||l==6)&&busy)
                    val=(x1==5&&busy==1?-3.f:lo<=reach[f][s]+4?.25f:-1.6f)+(l==6?.25f:0);
            }
            if(l==3||l==4){
                int u=z.p[l-3];
                if(x0==3&&u>20)val=-1.2f*(u-21)-.14f*pcost[f]-.11f*reach[f][s];
                if(x0==3&&!need&&u==lo){val=-1.5f;if(v==5)v=4;}
                if(x0==5&&u<=20){val=-.11f*max(u+1,reach[f][s])-.08f*minX[f];if(v==5&&u)v=4;}
            }
            if(l==7&&(x0==3||x0==5)&&z.items<0x1000000u)
                val=((x0==3?need:busy)?-4.7f:-1.2f);
            if(v==5)val+=.85f;
            if(nxt[s][v]/4==q/4)val-=3.f;
        }
        moves[6+l]=v;
        base[6+l]=val;
    }
"""+x[k:]
    (D/'options14.h').write_text(x,encoding='utf8')
    x=(D/'ppo14.cpp').read_text(encoding='utf-8-sig')
    x=x.replace('cook14.h','options14.h').replace('Width,8','Width,16').replace('out[8],soft[8]','out[16],soft[16]').replace('w[8]={}','w[16]={}').replace('logp[6]','logp[16]').replace('i<6','i<14').replace('j<6','j<14').replace('soft+6','soft+14').replace('out[6]','out[14]').replace('w[6]=','w[14]=')
    x=x.replace('int a=tr.sample(arg),b=other.act(z,t);','int m=tr.sample(arg),a=r.moves[m],b=other.act(z,t);').replace('r.move=a;r.prob=tr.soft[a]','r.move=m;r.prob=tr.soft[m]')
    x=x.replace('rate=.00115f','rate=.00078f').replace('if(layouts>1){clearBoard();cin.clear();cin.seekg(pos[gen()%layouts]);prepare();}','').replace('for(int e=0;e<batch;e++){total','for(int e=0;e<batch;e++){if(layouts>1 && e%4==0){clearBoard();cin.clear();cin.seekg(pos[gen()%layouts]);prepare();}total')
    (D/'menu14.cpp').write_text(x,encoding='utf8')
def run(args):
    m,c,bank,exe=args
    launch(args)
    path=D/'train'/(c.tag+m+'.json')
    d=read(path)
    d.update(program=sha(D/'menu14.cpp'),library=sha(D/'options14.h'))
    save(path,d)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('maps',nargs='+')
    p.add_argument('--seed',type=int,default=921584);p.add_argument('--batch',type=int,default=16)
    p.add_argument('--epochs',type=int,default=2);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--cycles',type=int,default=3000);p.add_argument('--every',type=int,default=500)
    p.add_argument('--init');p.add_argument('--tag',default='menu')
    c=p.parse_args()
    gen();exe=compile_policy('menu14')
    bank=makepool()
    with ThreadPoolExecutor(c.workers)as t:list(t.map(run,[(m,c,bank,exe) for m in c.maps]))

