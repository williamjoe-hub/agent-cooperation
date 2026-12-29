from lab25 import *
s=(D/'coach26.py').read_text()
s=s.replace('from bench25 import file','from shadowdata26 import model as file')
s=s.replace("    if group=='rotary':",'''    if group=='pilot':
        return names(m,'ppo')+names(m,'ppo')[::3]+names(m,'rotary')[:9]
    if group=='kitchen':
        return names(m,'ppo')+names(m,'raw')[::4]+names(m,'stress')
    if group=='weak':
        return names(m,'rotary')+names(m,'rotary')[8:]+names(m,'stress')+names(m,'ppo')[::4]
    if group=='rooms':
        return names(m,'ppo')+[f'mate{j}-{t}'for j in (0,1)for t in (0,32,64,96,128)]+names(m,'stress')+names(m,'ppo')[::4]
    if group=='corner':
        return [f'pg_{k}_{b}'for k in ['aurora','mosaic','garden']for b in range(6)]+[f'pg24_{k}'for k in [11,13,15,19,22]]+names(m,'rotary')[:6]
    if group=='rotary':''')
s=s.replace("D/'coach26.py'", "D/'looktrain26.py',ACT/'look26.h',ACT/'skills26.h',ACT/'miniroom26.h'")
s=s.replace("    momentum=[np.zeros_like(v)for v in p]",'''    if p[0].shape[0]<nx:p[0]=np.pad(p[0],((0,nx-p[0].shape[0]),(0,0)))
    assert all(v.shape==u.shape for v,u in zip(p,randomnet(rng,cfg.shape)))
    # The critic alone sees the sampled training partner and temperature.
    # The actor receives the same per-round observation as in the submitted version.
    teacher=[v.copy()for v in p]
    ID=N+10
    critic=[v.copy()for v in p]
    critic[0]=np.pad(critic[0],((0,ID),(0,0)))
    critic[4]=critic[4][:,-1:].copy();critic[5]=critic[5][-1:].copy()
    weighted=p+critic
    momentum=[np.zeros_like(v)for v in weighted]''')
s=s.replace('        return row,x,h,y,first','''        who=np.zeros((n,ID),'f')
        who[np.arange(n),partner+8]=3.4
        who[:,-2]=(temps-1.)*4.;who[:,-1]=np.arange(n)%2
        return row,x,h,y,first,who''')
s=s.replace('row,x,h,y,first=collect(e,False)','row,x,h,y,first,who=collect(e,False)')
s=s.replace('            _,_,before,v=forward(x,h,p)','''            _,_,before,_=forward(x,h,p)
            _,_,prior,_=forward(x,h,teacher)
            xx=np.concatenate([x,who[y[:,2].astype('i')]],axis=1)
            ca,cb,cc,cd,ce,cf=critic
            v=(np.tanh(np.tanh(xx@ca+cb)@cc+cd)@ce+cf).ravel()''')
s=s.replace('            scores=(adv-adv.mean())/max(.045,adv.std())','''            # Advantage normalization is shared across partners. Do not over-weight short busy actions.
            scores=(adv-adv.mean())/max(.045,adv.std())''')
s=s.replace('                    prob[pick]-=1.', '''                    delta+=cfg.clone*(.2+.8*(1-frac))*(prob-prior[ids])
                    prob[pick]-=1.''')
s=s.replace("                    dz[:,na]=cfg.vf*np.clip(u-returns[ids],-1.,1.)","                    dz[:,na]=0.")
s=s.replace("                    norm=sqrt(sum",'''                    u0=xx[ids]
                    f0=np.tanh(u0@ca+cb);f1=np.tanh(f0@cc+cd)
                    dv=cfg.vf*np.clip(f1@ce+cf-returns[ids,None],-1.,1.)/len(ids)
                    dv1=(dv@ce.T)*(1-f1*f1)
                    dv0=(dv1@cc.T)*(1-f0*f0)
                    grad=grad+(u0.T@dv0,dv0.sum(0),f0.T@dv1,dv1.sum(0),f1.T@dv,dv.sum(0))
                    norm=sqrt(sum''')
s=s.replace('                        p[j]-=rate*mu','                        weighted[j]-=rate*mu')
s=s.replace('guard=3250','guard=4800,clone=.017')
s=s.replace('    p.add_argument(\'--load\')','    p.add_argument(\'--load\')')
s=s.replace("history=history,validation=validation,elapsed=elapsed","history=history,validation=validation,elapsed=elapsed")
(D/'looktrain26.py').write_text(s,encoding='utf8')
for name,typ in [('look','look26'),('lookroom','lookroom26')]:
    p=D/'act'/('fork'+name+'.dll')
    import shutil
    if not p.exists():shutil.copyfile(D/'act'/(typ+'.dll'),p)
    else:assert sha(D/'act'/(typ+'.dll'))==sha(p)
print('ready')
