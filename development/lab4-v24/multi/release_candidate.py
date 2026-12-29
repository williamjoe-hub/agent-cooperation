"""Deploy the conservative early guard and a bounded doorway retreat."""
from pathlib import Path
D=Path(__file__).resolve().parent
src=(D/'active24.py').read_text(encoding='utf-8')
src=src.replace('resolve(self,k,z,i,r,m):','resolve(self,k,z,i,r):').replace('resolve(k,z,i,r,type(e).mode)','resolve(k,z,i,r)')
src=src.replace('                if m in (2,5,8):return 3 if s%4!=3 else 1\n','')
src=src.replace('(18 if m<4 else 30)','18').replace('(18 if m in (3,5,8)else 10)','10')
src=src.replace('    if min(r.mistake)<2','    if r.clan==2 and ((prob is not None and prob[6]>.2) or best/n<-.72):\n        return\n    if min(r.mistake)<2')
src=src.replace('class Free:\n','class Free:\n    """Give a cook stuck on the only service tile room to leave the station."""\n')
src=src.replace('        self.center=0\n','').replace('            self.center+=1\n','')
src=src.replace('from functools import lru_cache\n@lru_cache(256)','@lru_cache(256)')
src=src.replace('from likelihood24 import Est\n\n\nfrom robust import journeys\n','').replace('from dynamics import encode','from dynamics import encode\nfrom likelihood24 import Est\nfrom robust import journeys')
src=src.replace('        self.request=0\n','')
(D/'final24.py').write_text(src,encoding='utf-8')
(D/'evalfinal24.py').write_text((D/'evallane.py').read_text().replace('lane24','final24'),encoding='utf-8')
