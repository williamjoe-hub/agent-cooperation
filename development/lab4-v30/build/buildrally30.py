"""Anchored paired updates. Keep original kernels for the earlier pilot."""
from setup30 import *
import shutil
def replace_once(s,b,a):
    assert s.count(b)==1, b
    return s.replace(b,a)
def convert(s):
    if 'row[12]=a!=baseMove;' in s:
        return replace_once(s,'row[15]=','''// Log scores at the actual fork. They will be used as a prior for
    // the odds of each alternative vs the unmodified current policy.
    if(greedy==2&&choice>=0&&uniforms[2*i]<0.f){
        row[12]=jun::evaluate(y,h,choice%16);
        row[13]=strait::score(y,h,choice%16,a);
    }
    row[15]=''')
    if 'float delta=adv>0.f?' in s:
        return replace_once(s,'''float delta=adv>0.f?fminf(0.f,diff-adv):fmaxf(0.f,diff-adv);
        float grad=eta*fminf(1.4f,fmaxf(-1.4f,delta))*(.36f+fminf(.85f,fabsf(adv)*.51f))*z[6]/n;''','''// Advantage tilts the *previous* pair odds. Low-prior proposals
        // are discounted symmetrically instead of erasing existing skills.
        float prior=eta*z[5];
        float delta=diff-prior-adv;
        float grad=eta*.32f*fminf(1.52f,fmaxf(-1.52f,delta))*z[6]/(n*(1.f+.115f*prior*prior));''')
    if 'def ranked(' in s:
        s=replace_once(s,'weight=weight*np.where(regret>0,1.08,.67)','weight=weight*np.where(regret>0,1.,1.01)').replace('A genuine win over the incumbent gets preference.','Treat both directions of the comparison alike.')
        return replace_once(s,'z[:,:,:,7]=2.', '''old=data[:,:,12:14].reshape(count,-1,copies,2)
    paired=old-old[:,:,[0],:]
    z[...,5]=np.where(ids%16==parent%16,paired[...,1],paired[...,0])
    if valid.any():
        assert np.all(np.isfinite(z[...,5][valid]))
        assert np.max(np.abs(z[...,5][valid]))<60000
    z[:,:,:,7]=2.''')
    return s.replace('regatta30 as pref','rally30 as pref').replace("'regatta30.py'","'rally30.py'")
def main():
    backed=HOME/'nets/wtest/src'
    backed.mkdir(exist_ok=True,parents=True)
    for ext in ('30.py','train30.py','gpu30.py','roll30.cu','grad30.cu'):
        src=P/('regatta'+ext)
        target=P/('rally'+ext)
        val=convert(src.read_text('utf8')).replace('regattatrain','rallytrain').replace('regattagpu','rallygpu').replace('regattaroll','rallyroll').replace('regattagrad','rallygrad')
        if not target.exists() or target.read_text('utf8')!=val:target.write_text(val,'utf8')
        if ext in ('30.py','gpu30.py'):continue
        dst=P/('wake'+ext)
        orig=backed/dst.name
        if not orig.exists():shutil.copy2(dst,orig)
        val=convert(orig.read_text('utf8'))
        if val!=dst.read_text('utf8'):dst.write_text(val,'utf8')
        print(ext,sha(dst),sha(target))
if __name__=='__main__':main()
