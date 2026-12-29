from lab24 import *
def write(path,code):
    path.write_text(code,encoding='utf8',newline='\n')
where=D/'epsilon'
where.mkdir(exist_ok=True)
s=(D/'delta/router24.py').read_text()
s=s.replace('import brigade24','import brigade24, guide24, turn24, roam24')
s=s.replace('return lastcall24.choose(e,obs,old)','return roam24.choose(e,obs,lambda agent,o:lastcall24.choose(agent,o,old))')
s=s.replace('    return s.sent(specialist24.act(e,obs,old,m))',"""    if m in (0,1,6):
        return s.sent(guide24.act(e,obs,old,m,specialist24,int(m==1)))
    if m==7:
        return s.sent(turn24.play(e,obs,lambda:specialist24.act(e,obs,old,m)))
    return s.sent(specialist24.act(e,obs,old,m))""")
write(where/'router24.py',s)
write(where/'specialist24.py',(D/'delta/specialist24.py').read_text())
s=(D/'guide24.py').read_text().replace('import beacon24,','import turn24,beacon24,')
i=s.index('        if not hasattr(w,\'station\')')
j=s.index('    g=option(',i)
s=s[:i]+"""        if not hasattr(w,'clear'):w.clear=turn24.Access()
        a=turn24.service(e.k,s.previous,e.role,w.clear,0)
        if a is not None and (typ!=0 or w.clear.stand>=26):
            return decide24.commit(e,a)
"""+s[j:]
write(where/'guide24.py',s)
mix=read(D/'delta.json')
mix['1']['13']='cancel:6'
save(D/'epsilon.json',mix)
s=(D/'packdelta24.py').read_text()
s=s.replace("import router24')","import router24, lazy25')").replace("    return v\n","""    insert("service22.load(root", "lazy25.service(root")
    insert("play19.load(root", "lazy25.policy(root")
    return v
""")
s=s.replace("    for filepath in (D/'delta')", """    include(files,[D/p for p in ('beacon24.py','beacon24.npz','turn24.py','roam24.py','river24.py','road24.py','spare24.py')])
    include(files,[R/'unseen/release'/p for p in ('freight24.py','station24.py')])
    include(files,[R/'unseen/next25'/p for p in ('express25.py','lazy25.py')])
    for filepath in (D/'epsilon')""")
write(D/'packepsilon24.py',s)

