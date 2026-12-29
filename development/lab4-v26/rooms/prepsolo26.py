from pathlib import Path
s=Path('act/port26.cpp').read_text()
s=s.replace('#include "partner.h"','#include "partner.h"\n#include "solo26.h"')
s=s.replace('        return used;','        guide26(z,i,t,memo,empty,failure,h);\n        return used;')
Path('act/solo26.cpp').write_text(s)
s=Path('act/resume25.h').read_text().replace('    int norm=0;','    int norm=0;strategy26=config;')
Path('act/resumesolo.h').write_text(s)
Path('act/forksolo.cpp').write_text('''#include "solo26.cpp"
using forkmemory=Canto;
#include "resumesolo.h"
''')

