"""Package a frozen V5 reproduction kit. Run from the project root."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipInfo, ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


expected = dict(x.split() for x in (root / "logs/manifest.txt").read_text(encoding="utf-8-sig").splitlines())
assert digest(root / "oj.zip") == expected.pop("oj.zip")
with ZipFile(root / "oj.zip") as oj:
    assert sorted(oj.namelist()) == sorted(expected)
    for name, value in expected.items():
        assert digest(root / "src" / name) == value
        assert hashlib.sha256(oj.read(name)).hexdigest() == value

fixed = """README.md metadata.tex report.tex environment.yml NOTICE.txt public-maps.json
requirements-local.txt requirements-simulator.txt THIRD_PARTY_LICENSE_JAXMARL.txt
replay.html compare.html base/src/submission.py base/src/model.npz
build/dyna3.txt build/dyna4.txt build/charts5.py build/swarmfig.py build/comparefig.py build/report5.py
build/deliver5.py""".split()
items = {root / p for p in fixed}
for d in ("v4", "reference", "src", "build/qctest"):
    items.update(p for p in (root / d).rglob("*") if p.is_file()
                 and "__pycache__" not in p.parts and p.suffix in {
                     ".cpp",".csv",".gz",".html",".json",".md",".npz",".pdf",".py",".tex",".txt",".yml"
                 } and not (p.parent == root / "src" and p.name in {"gate.py","rebuild.py"}))
for d in ("build/singlecpu","build/supplytest"):
    items.update(p for p in (root/d).glob('*') if p.is_file() and p.suffix in {".py",".json",".md"})
for name in "layouts q curves response public5 transfer5 contrast5".split():
    items.add(root / "figures" / (name + ".pdf"))
for name in """final extra fresh results-final results-extra results-fresh failure
heldout-current heldout-v3 heldout-current-summary heldout-v3-summary verify cold latency5
v5-comparison independent blind strangers-jax trace5 neural_training neural_selftest schedules
improve candidate vs4 longqtest chanceqtest breakdown5""".split():
    items.add(root / "logs" / (name+".json"))
items.update(root / "logs" / name for name in ("manifest.txt","neural_partner.npz"))
for name, num in [("roll",20),("extraq",12)]:
    trajectories=list((root / "logs").glob(name+"-*.json.gz"))
    assert len(trajectories)==num
    items.update(trajectories)
file = root / 'reproduction.zip'
with ZipFile(file, 'w') as z:
    for p in sorted(items):
        assert p.is_file() and not p.is_symlink()
        key=p.relative_to(root).as_posix()
        payload=p.read_bytes()
        if p.suffix==".py":
            compile(payload, key, "exec")
        if p.suffix==".json":
            json.loads(payload)
        info=ZipInfo(key,(2026,1,1,0,0,0))
        info.external_attr=0o100644<<16
        info.create_system=3
        z.writestr(info,payload,compress_type=ZIP_DEFLATED)
with ZipFile(file) as z:
    assert z.testzip() is None and len(set(x.lower() for x in z.namelist()))==len(items)
    print(len(items), "files", sum(x.file_size for x in z.infolist()), "bytes uncompressed")
print(file.stat().st_size, digest(file))
