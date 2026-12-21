from inspect12 import *
s=(D/'four.cpp').read_text(encoding='utf8')
raw=(D.parents[2]/'lab4-v7/v6/src/search.cpp').read_text(encoding='utf8')
raw=raw.replace('return !relay && h==3;', 'return !relay && (h==3 || (h==5&&c==18&&mode12==1) ||(h==9&&c==21&&mode12==2));').replace('inline bool valid','int mode12=0;\ninline bool valid')
raw=raw.replace('*(h==3?1:2)','*(h==3?1:h==5?2:3)').replace('h=itemAt(z,c)==1?3:5;', 'h=itemAt(z,c)==1?3:itemAt(z,c)==2?5:9;')
s=s.replace('#include "search.cpp"',raw)
s=s.replace('__builtin_ia32_pext_si(z.items,0x55)','(__builtin_ia32_pext_si(z.items,0x55) + 16*((z.items&(mode12==1?2:128))!=0))')
s=s.replace('idx==4?16:', 'idx==4?32:').replace('config();','config();mode12=dir/100;')
s=s.replace('if(itemAt(z,c))x+=(c==19||c==20)?5:3;', 'if(itemAt(z,c))x+=itemAt(z,c)==3?42:itemAt(z,c)==2?3:(c==19||c==20)?5:3;')
s=s.replace('}else if(idx==4&&dir>30){','}else if(idx==4&&dir==30){')
s=s.replace('155000000','185000000')
(D/'assist.cpp').write_text(s,encoding='utf8')

