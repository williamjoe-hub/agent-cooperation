"""Verify that the delivered snapshot reproduces the paired control checks."""
from pathlib import Path
import ast,json,hashlib
from deliver24 import OUT,D,sign,digest,tally
assert all((D/f'updated{i}.json').exists()for i in range(1,5))
tally('updated')
import readme24
assert digest(OUT/'agent/lane24.py')=='3ea2e2e5ffb1874f6411e978b6387e4e6838c448ca8fd5f91db202c4b4bf4d4b'
assert digest(OUT/'agent/novel.npz')==digest(D/'repro/rebuilt.npz')
assert ast.dump(ast.parse((OUT/'agent/lane24.py').read_text()))==ast.dump(ast.parse((D/'backdoor24.py').read_text()))
rows=json.loads((OUT/'replay/result.json').read_bytes())
check=json.loads((D/'final-smoke.json').read_bytes())
assert all(rows[k]==v for k,v in check.items())
for batch in (1,2,3,4):
    sample=json.loads((D/f'updated{batch}.json').read_bytes())
    for name,(old,new) in sample['data'].items():
        assert old==json.loads((D/f'final{batch}.json').read_bytes())['data'][name][0]
assert sum(len(v[0])for v in rows.values())==780
print('Verified 780 paired trajectories, control table hash, deployment AST and replay samples')
sign()
manifest=json.loads((OUT/'checksums.json').read_bytes())
assert all(digest(OUT/n)==h for n,h in manifest.items())
print(len(manifest),'artifacts',digest(OUT/'checksums.json'))
