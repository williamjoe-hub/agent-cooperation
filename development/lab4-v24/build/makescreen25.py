from pathlib import Path
D=Path(__file__).resolve().parent
s=(D/'compare24.py').read_text()
s=s[:s.index('        orig=sp.act')]+'''        import deploy25,guide24
        record=sp.Record.observe
        def memo(w,e,m):
            if w.old is e.sense24.previous:return
            return record(w,e,m)
        sp.Record.observe=memo
        sg=sp.act;gg=guide24.act
        def action(e,obs,old,m,*extra):
            parent=gg if extra else sg
            def prior():return parent(e,obs,old,m,*extra)
            if m not in (1,4,6,7):return prior()
            return deploy25.invoke(e,obs,m,prior,D/'nets'/c.net,int(group.split('-')[-1]))
        sp.act=guide24.act=action
'''+s[s.index('    from frontier24 import guard'):]
s=s.replace('            batch=c.n','''            if israw:data=read(D/'scratchtest/base'/f'{m}_{name}.json')
            batch=c.n''')
s=s.replace("            seed=data.get('seed',c.seed)","            batch=len(data['orders'][0]);seed=data.get('seed',c.seed)")
s=s.replace('                    o=[initial(spec,s)for s in seeds]','''                    if israw:seeds=[seed+7919*l+791*m for l in range(batch)]
                    o=[initial(spec,s)for s in seeds]''')
s=s.replace("    run(p.parse_args())","    p.add_argument('--net',default='study1.npz')\n    run(p.parse_args())")
(D/'screen25.py').write_text(s,'utf8',newline='\n')
