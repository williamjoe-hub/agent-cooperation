"""Persistent latent work styles, causal branching and separate policy-selection data."""
from pathlib import Path
P=Path(__file__).parent
def read(key):
    return (P/key).read_text('utf8')
def write(key,s):
    (P/key).write_text(s,encoding='utf8',newline='\n')
def sub(x,a,b):
    assert a in x,a
    return x.replace(a,b)
x=read('lightroll30.cu')
x=sub(x,'float belief[64];','float belief[64];int contract;')
x=sub(x,'float temperature;int seed;', 'float temperature;int contract;')
x=sub(x,'lanes[i].z=z;', 'lanes[i].z=z;lanes[i].contract=e[i].contract;')
x=sub(x,'if(branch||imitate)cur.z.macro=-1;', 'if(branch||imitate||(cur.contract>0&&step==(cur.contract>>3)))cur.z.macro=-1;')
hit='    row[8]=code;'
extra=r'''
    // Side preferences have zero effect on deployment rewards. Early in training
    // each sibling also receives credit for shouldering a different workload.
    int flag=(cur.contract>0 && t>=(cur.contract>>3))?(cur.contract&7):0;
    float prep=(f-2.f*(code==2))*.190f;
    float meal=(k-2.f*(code==3))*.324f+(s-2.f*(code==4))*.286f;
    float assist=0.f;
    if(flag==1)assist=prep-meal;              // Provisioning
    if(flag==2)assist=meal-prep;              // Service
    if(flag==3)assist=prep+meal;              // Independent
    if(flag==4)assist=-prep-meal-.075f*j;     // Yield space
    if(flag==5)assist=.20f*(code==5)+.12f*(code==6)-.04f*(j||z.still[0]>1);  // Relay
'''
x=sub(x,hit,extra+hit)
x=sub(x,'row[12]=a!=baseMove;', 'row[12]=assist;')
write('dialroll30.cu',x)
x=read('lighthousepred30.cu')
needle='lighthouse::context(x+i*lighthouse::NFULL+1408,base+128,base,deep,logit,j);'
z=r'''
    // This suffix is constant once activated, so each work style can be folded
    // into a single hidden bias without adding any inference operations.
    if(j<32){
        int style=(cur.contract>0 && cur.z.t>=(cur.contract>>3))?(cur.contract&7):0;
        x[i*lighthouse::NFULL+1632+j]=(style && j<30 && j%5+1==style)?1.375f:0.f;
    }'''
x=sub(x,needle,needle+z)
write('dialpred30.cu',x)
x=read('lightgpu30.py')
x=sub(x,'lightroll30.cu','dialroll30.cu')
x=sub(x,'lighthousepred30.cu','dialpred30.cu')
x=sub(x,'teacher=None,debug=False):','teacher=None,debug=False,joint=-1):')
x=sub(x,'        continuation=[]',r'''        if joint>=0:
            assert copies==6 and not span
            # Only teammates and opening decisions have shared exogenous randomness.
            # After the assignment is made, the actors draw independently.
            horizon=400 if greedy else joint
            g=noise[:horizon].reshape(horizon,n//copies,copies,2)
            g[:,:,:,0]=g[:,:,:1,0].copy()
        continuation=[]''')
write('dialgpu30.py',x)
for mode in ('pub','train'):
    x=read('light'+mode+'30.py')
    for a,b in [('lightgpu30','dialgpu30'),('lighttrain30','dialtrain30'),('lightpub30','dialpub30'),('lightroll30','dialroll30'),('lighthousepred30','dialpred30'),('makelight30','makedial30')]:
        x=x.replace(a,b)
    x=sub(x,'import ','import ')
    x='import dialmix30 as dial\n'+x
    if mode=='train':
        x=sub(x,"if len(w['A'])==1664:return model_read(path)", """if len(w['A'])==1664:
            unit=model_split(model_read(path).copy())
            unit['A'][1632:]=0
            return tr.joined(unit.values())""")
    x=sub(x,"'dialgpu30.py','", "'dialgpu30.py','dialmix30.py','")
    x=sub(x,'    for j in range(1,cfg.steps+1):',
        '    box=dial.Basket(cfg,'+('path' if mode=='train' else 'target')+')\n    for j in range(1,cfg.steps+1):')
    x=sub(x,'        paired=rng.random()<cfg.freq',"""        gate=box.measure(j)
        paired=not gate and rng.random()<cfg.freq""")
    x=sub(x,'        span=int(rng.choice(cfg.lengths)) if paired else 0',"""        if not paired:copies=6
        span=int(rng.choice(cfg.lengths)) if paired else 0""")
    x=sub(x,'        out=net.rollout(sample,int(rng.integers(1,1<<30)),greedy=2 if paired else 0,eta=eta,shape=cfg.shape,span=span,copies=copies)',"""        pos=box.pair(sample,paired,copies,rng,gate)
        out=net.rollout(sample,int(rng.integers(1,1<<30)),greedy=2 if paired else int(gate),eta=eta,shape=cfg.shape,span=span,copies=copies,joint=pos)
        if gate:
            box.observe(j,pos,net,out,sample,m)
            continue
        if not paired:box.credit(j,out,pos)""")
    x=sub(x,'    net.close()', '    box.flush()\n    net.close()')
    var='parser0' if mode=='train'else 'arg'
    x=sub(x,'    pref.extend('+var+')','    pref.extend('+var+')\n    dial.extend('+var+')')
    x=sub(x,'        if j%cfg.save==0 or j==cfg.steps:', '        if j%cfg.save==0 or j==cfg.steps:box.flush()\n        if j%cfg.save==0 or j==cfg.steps:')
    write('dial'+mode+'30.py',x)

