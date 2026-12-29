"""Archive the supplementary nominal ablation separately from the initial protocol."""
from bundle_validation import D,ROOT,save,sha,bundle
from tabulate import SETS
def main():
    files=[D/'nominal.py',D/'ablate.py']
    for g in ('reserve','holdwarm','sampled','rules'):
        files.extend(D/'subtotal'/(n+'-nominal-raw-0.json')for n in SETS[g])
    groups=('reserve','holdwarm','sampled','rules','direct','pose','distance','garden','check')
    files.extend(D/'subtotal'/('ablation-'+g+'.json')for g in groups)
    assert all(f.exists() for f in files)
    files+=[D/f for f in ('nominalBC.log','nominalPG.log','nominalRule.log','ablateBC.log','ablatePG.log','ablateRule.log')]
    archive=bundle('ablation',files)
    (ROOT/'check_ablation.py').write_bytes((D/'check_ablation.py').read_bytes())
    save(ROOT/'ablation-hashes.json',{p.name:sha(p)for p in (archive,ROOT/'scores.zip')})
if __name__=='__main__':main()

