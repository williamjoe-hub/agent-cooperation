from pathlib import Path
p=Path('mplan.cpp').read_text()
s=p.replace('if(kind==0||kind==4)z.s','if(kind==0)z.s')
s=s.replace('for(style=0;style<3;style++){','for(style=0;style<3;style++){\n   if(filterBank&&!(filterBank&(1<<style)))continue;')
s=s.replace('int main(int argc,char**argv){','#include "end24.h"\nint main(int argc,char**argv){')
s=s.replace(' store24();',' store24();\n if(argc>10)finish24(atoi(argv[10]));')
Path('fin24.cpp').write_bytes(s.encode())

