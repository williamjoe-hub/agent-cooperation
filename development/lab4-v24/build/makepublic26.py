from pathlib import Path
D=Path(__file__).resolve().parent
s=(D/'deploy25.py').read_text()
s=s.replace('    if version>=90:', '''    if 6<=version<=15:
        if t<12:return
        if err<=.08*t or p[0]>.55 or err<2:return
        raw=p[5]>.48 and p[5]>p[4] or p[5]>.20 and p[5]>p[4] and w.stat.features()[-1]>.07
        warm=p[4]>.42 or p[4]>.22 and p[4]+p[5]>.68
        if version>=9 and likely>.37 and not raw:warm=True
        if m==4:
            if (warm or (raw and version in (6,8,9,10,11,12,13))) and not (version==11 and raw and w.sold*2>w.fed):
                return 'market600' if version in (6,7,9) else 'market1200' if version in (8,10) else 'market800'
        if m==6 and warm and not raw:
            return 'piers800' if version not in (8,10,12) else 'piers1600'
        if m==1 and raw and not warm:return 'cross500'
        if m==7 and (warm and version in (6,7,9,10) or raw and version in (7,8,10,11)):
            return 'locks1200' if version in (6,9) else 'locks800'
        return
    if version>=90:''')
s=s.replace("    if version<90:","    if version<90 and version not in (8,10,12):")
(D/'public26.py').write_text(s,encoding='utf8',newline='\n')
s=(D/'screen25.py').read_text().replace('deploy25','public26').replace('study1.npz','study2.npz')
s=s.replace('        sp.act=guide24.act=action','        sp.act=guide24.act=action')
(D/'probe26.py').write_text(s,encoding='utf8',newline='\n')

