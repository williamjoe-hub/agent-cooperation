"""Keep dominant stock types on main transfer points and allow off-pattern transfer locations temporarily."""
from pathlib import Path
p=Path('bank30.hpp')
s=p.read_text(encoding='ascii')
s=s.replace(' bool valid(U bits){',r'''
 const char *pref=nullptr;
 int prefN=0,altLoad=2,allFood=4,altHand=4;
 inline bool spill(int j,int h)const{
    return j>=primary||(j<prefN&&pref[j]!='0'&&pref[j]-'0'!=h);
 }
 bool valid(U bits){''')
s=s.replace('n++;e+=(j>=primary);','n++;e+=spill(j,h);').replace('n<=ownedLimit&&e<=extras','n<=ownedLimit&&e<=extras&&(e==0||n<=altLoad)')
s=s.replace('   held=opt("BANK_HELD",5);',r'''   held=opt("BANK_HELD",5);
   pref=getenv("BANK_PREF");prefN=pref?strlen(pref):0;
   allFood=opt("BANK_RAWLIMIT",4);altHand=opt("BANK_ALTHAND",4);altLoad=opt("BANK_ALT",3);''')
s=s.replace('tmp.optional+=j>=primary;', 'tmp.optional+=spill(j,h);')
s=s.replace('bool addOnion=food<need||(heat&&food<maxFood);','bool addOnion=(food<allFood)&&(food<need||(heat&&food<maxFood));')
s=s.replace('if(s<=1&&occupied+(b!=0)>=held)continue;', 'if(s<=1&&occupied+(b!=0)>=(stk.optional?altHand:held))continue;')
s=s.replace('     pile=stk.step[j][h];','     pile=stk.step[j][h]; if(h&&bank[pile].optional&&occupied+(b!=0)+1>altHand)continue;')
Path('wind30.hpp').write_text(s,encoding='ascii')
s=Path('bank30.cpp').read_text(encoding='ascii').replace('bank30.hpp','wind30.hpp').replace('n*11','n*9')
Path('wind30.cpp').write_text(s,encoding='ascii')
p=Path('search30.py')
s=p.read_text(encoding='utf-8-sig')
if "solver=='wind30'" not in s:
    s=s.replace("    tag+='_'+hashlib", "    if solver=='wind30':tag+='_'+''.join(os.environ.get(name,'-')for name in ('BANK_PREF','BANK_ALT','BANK_RAWLIMIT','BANK_ALTHAND'))\n    tag+='_'+hashlib")
p.write_text(s,encoding='utf8')
