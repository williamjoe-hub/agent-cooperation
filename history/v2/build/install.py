from pathlib import Path
d=Path("src")
f=(d/"cross.py").read_text(encoding="utf-8-sig")
selection="""OPTIONS = (
    # horizon, beam, time cost, progress preference, terminal progress, staging
    (70, 11, 0.032, 0.002, 0.80, True),
    (91, 22, 0.033, 0.002, 0.82, True),
    (77, 21, 0.030, 0.005, 0.84, False),
    (102, 14, 0.025, 0.003, 0.76, False),
    (97, 16, 0.036, 0.005, 0.78, True),
    (72, 14, 0.022, 0.004, 0.85, True),
)


"""
f=f[:f.index("OPTIONS = ")] +selection+f[f.index("class Cross"):]
g=Path("build/enhance/cross.py").read_text()
new=g[g.index("    def temporal"):g.index("    def search")].replace("def temporal","def search")
f=f[:f.index("    def search")]+new+f[f.index("@lru_cache(maxsize=4096)"):]
f=f.replace('        buckets =', '''        # Protect long trips from being pruned by many quick exchanges at the
        # counter. Each interaction advances at least one six-step time bin.
        buckets =''')
(d/"cross.py").write_text(f)
p=d/'team.py'
p.write_text(p.read_text(encoding="utf-8-sig").replace('def solve(k, state, horizon, option):','@lru_cache(256)\ndef solve(k, state, horizon, option):'))

