from setup30 import *
def make(source,target,rules):
    t=(D/source).read_text(encoding='utf8')
    for old,new in rules:
        assert old in t,old
        t=t.replace(old,new)
    (P/target).write_text(t,encoding='utf8')
if __name__=='__main__':
    make('jointcore29.hpp','beacon30.hpp',[
        ('NIN+384','NIN+576'),
        ('    int features(', '    #include "traffic30.inc"\n    int features('),
        ('n=work29(z,i,t,x,h,n);assert','n=work29(z,i,t,x,h,n);n=traffic30(z,i,t,x,h,n);assert')])
    make('jointsim29.hpp','nav30.hpp',[('jointcore29.hpp','beacon30.hpp')])
    make('jointcatalog29.py','navcatalog30.py',[
        ('from common29 import *','from setup30 import *'),
        ('from joint29 import frames','from beacon30 import frames'),
        ("BUILD/'jointsim29.dll'","P/'nav30.dll'"),
        ('1152','1344')])
    make('jointtrain29.py','navtrain30.py',[
        ('from jointcatalog29 import *','from navcatalog30 import *'),
        ("where=BUILD/'nets'","where=HOME/'nets'"),
        ('d=1152','d=1344'),('adjust[:-256]','adjust[:-192]'),
        ("BUILD/'jointsim29.dll'","P/'nav30.dll',P/'beacon30.hpp',P/'traffic30.inc',P/'beacon30.py',P/'navcatalog30.py',P/'mkbeacon30.py'"),
        ('if step%20==0:budget()','if step%20==0:budget(3040)')])

