from pathlib import Path
p=Path('b26.py')
s=p.read_text()
if 'import scout26'not in s:
    s=s.replace("    if os.getenv('QUICK')",'''    if n.startswith("meteor_"):
        import meteor26
        return meteor26.peer(n,seeds,i)
    if os.getenv('QUICK')''')
    s=s.replace('        import patch26\n        patch26.install(a.tag)','''        if a.tag.startswith('x-'):
            import scout26
            scout26.install(a.tag)
        else:
            import patch26
            patch26.install(a.tag)''')
    p.write_text(s)
p=Path('patch26.py');s=p.read_text()
if 'import Pilot'not in s:
    s=s.replace("        from transpilot26 import Transit,readchart,Track","""        if extras[0].startswith('watch'):
            from watchpilot26 import Pilot as Transit,readchart,Track
        else:
            from transpilot26 import Transit,readchart,Track""")
    p.write_text(s)
s=Path('../../lab4-v25/rooms/bcfit.py').read_text()
s=s.replace("from hall import guard","from b26 import guard, V, W, SRC\nsys.path.append(str(V))").replace("D = Path(__file__).resolve().parent","sys.path[:0]=[str(W),str(SRC)]\nD = Path(__file__).resolve().parent").replace("984123991","1178851293").replace("comet_","meteor_").replace("guard(3200)","guard(3650)")
Path('meteor26.py').write_text(s)

p=Path('b26.py')
s=p.read_text()
if 'import hook26'not in s:
    s=s.replace("        if a.tag.startswith('x-'):","""        if a.tag.startswith('hook-'):
            import hook26
            hook26.install(a.tag)
        elif a.tag.startswith('x-'):""")
    p.write_text(s)

