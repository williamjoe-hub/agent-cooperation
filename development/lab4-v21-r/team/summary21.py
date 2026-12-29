from pathlib import Path
from collections import Counter
import json,hashlib
D=Path(__file__).resolve().parent
def measure(entries):
    a=[v for r in entries for v in r['v20']]
    b=[v for r in entries for v in r['v21']]
    diff=Counter(v-u for u,v in zip(a,b))
    assert len(a)==len(b)==len(entries)*16 and min(diff)>=0
    return {'maps':len(entries),'n':len(a),'orders':[sum(a),sum(b)],'gain':sum(b)-sum(a),'losses':0,'ties':diff[0],'time1':max(r['time1']for r in entries),'time24':max(r['time24']for r in entries),'max':max(r['max']for r in entries)}
def main():
    report={'script':hashlib.sha256((D/'verify21.py').read_bytes()).hexdigest(),'module':hashlib.sha256((D/'team21.py').read_bytes()).hexdigest()}
    for cohort,files in {'development':['dev','walls'],'holdout':['blind']}.items():
        entries=sum([json.loads((D/f'audit-{tag}.json').read_bytes())for tag in files],[])
        assert len(entries)==(58 if cohort=='development' else 50)
        summary={family:measure([r for r in entries if r['family']==family]) for family in ('handoff','multiroom','bottleneck')}
        summary['all']=measure(entries)
        print(cohort,summary)
        report[cohort]=summary
    (D/'summary21.json').write_text(json.dumps(report,indent=1))
if __name__=='__main__':main()
