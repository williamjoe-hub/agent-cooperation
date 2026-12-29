"""Run several independent maps in a single process without manual cache eviction."""
from finalpairs26 import *
def run():
    template=submission.Agent(artifact)
    records=[]
    for j in (495,450,140,185,189,422):
        power(4080)
        if j in (495,450):
            ref=WORK/'hotold';expected=WORK/'hotfinal'
        elif j==140:
            ref=WORK/'hold';expected=None
        else:
            ref=WORK/'v25gold';expected=WORK/'fresh26'
        row,A=paired(j,template,ref)
        if expected is not None:
            old=json.loads((expected/f'{j}.json').read_text())
            assert row['base']['digest']==old['base']['digest']
        assert min(row['delta'])>=0
        records.append(dict(j=j,score=row['base']['score'],gain=sum(row['delta']),digest=row['base']['digest'],
                            peak=row['base']['peak'],total=row['base']['total'],memory=mem()))
        (WORK/'chain26.json').write_text(json.dumps(records,indent=1))
if __name__=='__main__':run()

