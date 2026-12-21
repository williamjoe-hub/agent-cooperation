"""Build the reproducibility archive from the frozen evaluation directory."""
from pathlib import Path
import hashlib
import json
import sys
from zipfile import ZipInfo, ZipFile, ZIP_DEFLATED
root = Path(__file__).resolve().parents[1]
draft = "--draft" in sys.argv
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
expected = dict(x.split() for x in (root / "logs/manifest.txt").read_text(encoding="utf-8-sig").splitlines())
sha = expected.pop("oj.zip")
archive = root / "oj.zip"
if not archive.exists(): archive=root / "build/repacked.zip"
assert digest(archive) == sha
with ZipFile(archive) as oj:
    assert sorted(oj.namelist()) == sorted(expected)
    for name, value in expected.items():
        assert digest(root / "src" / name) == value
        assert hashlib.sha256(oj.read(name)).hexdigest() == value
fixed = """README.md metadata.tex report.tex environment.yml NOTICE.txt public-maps.json
requirements-local.txt requirements-simulator.txt THIRD_PARTY_LICENSE_JAXMARL.txt
compare.html build/addendum6.py build/report6.py build/charts6.py build/swarmfig.py build/deliver6.py
build/qverify6.json build/deliver6.json build/patient6.json build/full6.json build/train6.txt
build/runtime6/check.py build/runtime6/results.json""".split()
items = {root/p for p in fixed}
for d in ("v5", "reference/src","base/src", "src/arena", "build/zoo6", "build/adapt6","build/progress6","build/unseen6","build/cook6","build/serving6","build/feeder6"):
    items.update(p for p in (root/d).rglob("*") if p.is_file() and
                 "__pycache__" not in p.parts and p.suffix in {
                     ".cpp",".csv",".gz",".html",".json",".md",".npz",".pdf",".py",".tex",".txt",".yml"
                 } and not (p.suffix==".txt" and d.startswith("build/")))
for d in ("build/alley6","build/field6","build/runtime6"):
    items.update(p for p in (root/d).glob("*") if p.suffix in {".py",".md"})
for name in "fresh final".split():items.add(root/"build/alley6"/(name+".json"))
for name in "grid2 grid3 profiles firm narrow combined".split():items.add(root/"build/field6"/(name+".json"))
items.update((root/"src").glob("*.cpp"))
items.update(root/"src"/k for k in expected)
items.update(root/"src"/k for k in """manifest.txt cold.py strangers.py partner_summary6.py benchmark.py freeze.py verify.py results.py
build_replay.py replay.template.html heldout.py blind.py evaluate.py neural_partner.py policy_lib.py
legacy6.py legacy_stats6.py zoo_eval.py zoo_stats.py paired6.py pairs6.template.html
checkq6.py context6.py explore6.py extend6.py train_gate6.py rebuild6.py make_values.py
offline.py graph.py dyna.py validate_sim.py""".split())
for name in "layouts q curves response public5 transfer5 contrast5 cross6".split():
    items.add(root / "figures" / (name + ".pdf"))
for name in """final failure results-final verify training-gate6 extend6 neural_training
partner-summary6 zoo-v5 zoo-v6 zoo-comparison legacy6 legacy-comparison6""".split():
    items.add(root/"logs"/(name+".json"))
items.update(root/"logs"/n for n in ("manifest.txt","neural_partner.npz"))
for name, num in [("roll",20),("extraq",12),("style6",20)]:
    files=list((root / "logs").glob(name+"-*.json.gz"))
    assert len(files)==num
    items.update(files)
if draft: items = {f for f in items if f.is_file()}
else:
    assert sha[:24] in (root/"report.tex").read_text(encoding="utf-8-sig")
    assert json.loads((root/"build/runtime6/results.json").read_bytes())["archive_sha256"]==sha
file=root/"reproduction.zip"
with ZipFile(file, 'w') as z:
    for p in sorted(items):
        assert p.is_file() and not p.is_symlink(),p
        key=p.relative_to(root).as_posix()
        payload=p.read_bytes()
        if p.suffix==".py":compile(payload, key, "exec")
        if p.suffix==".json":json.loads(payload)
        info=ZipInfo(key,(2026,1,1,0,0,0))
        info.external_attr=0o100644<<16
        info.create_system=3
        z.writestr(info,payload,compress_type=ZIP_DEFLATED)
with ZipFile(file) as z:
    assert z.testzip() is None and len(set(x.lower() for x in z.namelist()))==len(items)
    print(len(items), "files", sum(x.file_size for x in z.infolist()), "bytes uncompressed")
print(file.stat().st_size, digest(file))



