from lab24 import *
from pace24 import replace
def make():
    assert sha(R/'rooms/release/agent/brigade24.py')=='acbc75df54e882c8d6f71e1d4656941839b1c1e37700d20519bcee5462b90571'
    assert sha(R/'newself/release/early24.py')=='b47210e0caa529e7279b417c13afcf233856f456adab3a831e58050349c32030'
    run=D/'delta'
    run.mkdir(exist_ok=True)
    spec=read(D/'gamma.json')
    spec['0']['6']='cancel'
    spec['6']['10']='join:6'
    save(D/'delta.json',spec)
    s=(D/'specialist24.py').read_text('utf8')
    s=replace(s,'import evidence24','import exit24\nimport evidence24') if '\nimport evidence24' in s else 'import exit24\n'+s
    s=replace(s,'    if raw(e,m,w,p):','''    if m==0:
        warm,fresh,a,b,gap,margin=w.stat.features()
        if raw(e,m,w,p) and (margin>.06 or p[5]>.82 and margin>-.05):
            return 10
        if group==6 or p[4]>.38 or p[4]+p[5]>.56:
            return 6
        if err>=.15*t and (w.since>=23 or r.drought>=26):
            return 6
    if raw(e,m,w,p):''')
    s=replace(s,'        if m==6 and w.fed*22>=t and w.held>0:return -1','        if m==6 and t<22 and not w.fed and not w.held:return -1')
    s=replace(s,'    if e.active:return old(e,obs)','''    if e.active:return old(e,obs)
    if m==0:
        if not hasattr(w,'station'):w.station=Record()
        if r.t<12 or min(s.loss)>=.079*r.t or w.since>=25:
            a=exit24.select(e,w.station,0)
            if a is not None:return a''')
    (run/'specialist24.py').write_text(s,encoding='utf8')
    s=(D/'router24.py').read_text('utf8')
    a=s.index('        if r.t>=21 and not w.fed')
    b=s.index('            return s.sent(pilot24',a)
    gate=s[a:b].strip()[3:-1]
    s=s[:a]+f'''        gate={gate}
        move=brigade24.action(e,obs,gate)
        if move is not None:return s.sent(decide24.commit(e,move))
        if gate:
'''+s[b:]
    s=replace(s,'import specialist24,','import brigade24\nimport specialist24,')
    (run/'router24.py').write_text(s,encoding='utf8')
    s=(D/'pack24.py').read_text('utf8')
    s=replace(s,"    insert('import service22","    insert('from pair22 import Team','from early24 import Team')\n    insert('import service22")
    s=replace(s,"R/'team/peer'","R/'team/release'")
    s=replace(s,"R/'shortcuts/release/shortcuts24.npz'","R/'shortcuts/release/extended/shortcuts24.npz'")
    s=replace(s,"    for n,p in files.items():","""    include(files,[R/'newself/release/early24.py',R/'rooms/release/agent/brigade24.py',D/'exit24.py'])
    for filepath in (D/'delta').glob("*.py"):files[filepath.name]=filepath
    for n,p in files.items():""")
    (D/'packdelta24.py').write_text(s,encoding='utf8')
if __name__=='__main__':make()

