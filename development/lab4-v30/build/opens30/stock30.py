from pathlib import Path
s=Path('bank30.hpp').read_text(encoding='ascii')
s=s.replace('bool addOnion=food<need||(heat&&food<maxFood);','bool addOnion=food<maxFood;')
Path('stock30.hpp').write_text(s,encoding='ascii')
s=Path('bank30.cpp').read_text(encoding='ascii').replace('bank30.hpp','stock30.hpp').replace('n*11','n*10')
Path('stock30.cpp').write_text(s,encoding='ascii')
