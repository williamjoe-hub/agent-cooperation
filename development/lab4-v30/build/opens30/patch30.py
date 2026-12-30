from pathlib import Path
p=Path('emit30.py')
s=p.read_text(encoding='utf-8-sig')
idx=s.index("base=base.replace('  int n;f>>n;'")
s=s[:idx]+"""base=base.replace('   roots.push_back',r'''   if(shelves&&opt("BANK_RAW",0)){
      int match=-1;
      for(int j=0;j<int(bank.size());j++)if(bank[j].word==shelves){match=j;break;}
      if(match<0)throw runtime_error("unavailable initial stock");
      shelves=match;
   }
   roots.push_back''')
"""+s[idx:]
p.write_text(s,encoding='utf8')
p=Path('prefix30.py');s=p.read_text(encoding='utf-8-sig').replace("'BANK_CORE':'4'","'BANK_RAW':'1','BANK_CORE':'4'");p.write_text(s)
p=Path('meta30.py');s=p.read_text(encoding='utf-8-sig');s=s.replace("move=loc+'- '+' eop   s'[0] if False else loc+'- '+","move=loc+'- '+");p.write_text(s,encoding='utf8')
p=Path('merge30.py');s=p.read_text(encoding='utf-8-sig').replace("else -q//4 if q%4==0 else -(q//4)","else -(q//4)");p.write_text(s,encoding='utf8')
