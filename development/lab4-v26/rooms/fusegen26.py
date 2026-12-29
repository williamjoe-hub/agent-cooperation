from pathlib import Path
s=Path('act/resume25.h').read_text()
s=s.replace('fork=info25[2];','fork=info25[2]%500,kind=info25[2]/500;\n        int lastmodel=kind;')
s=s.replace('        reset24(v);','''        if(fork==400){
            int orders=0;
            for(int u=0;u<400;u++)orders+=orig[u*24+10];
            result[6*b]=orders;continue;
        }
        reset24(v);''')
s=s.replace('                    pick=policy->choose(x,h,0,true);','''                    int pickmodel=combine26(mem,z,i,t,kind,config);
                    const Fn *head=policy+pickmodel;
                    pick=head->choose(x,h,0,true);lastmodel=pickmodel;''')
s=s.replace('if(config>0 &&','if(').replace('int alt=policy->choose','int alt=head->choose')
s=s.replace('            int r=peers[k].sample(z,t,1.f,j,u);','            int r=t<fork?f[7]:peers[k].sample(z,t,1.f,j,u);')
s=s.replace('ptr[2]=miss;', 'ptr[2]=lastmodel;')
Path('act/resumefuse.h').write_text(s)

