"""Check that a clean reproduction tree can initialize every evaluation partner and produce valid actions."""
from auditfinal24 import SUITES,design,read,R
from dynamics import initial
from collections import Counter
def main():
    counts=Counter()
    for suite in SUITES:
        cfg=design(suite)
        original=read(R/'logs'/f'base-{suite}.json')
        for i,m in enumerate(original['maps']):
            for row in cfg.rows24(suite,i,m):
                if row['role']==-1:continue
                n=row['partner'];side=1-row['role']
                seeds=row[f'seeds{side}'][:1]
                if n in cfg.NAMES:
                    peer=cfg.peer(n);peer.reset(seeds,side)
                else:peer=cfg.opponent(n,i,seeds,side)
                obs=initial(m,int(seeds[0]))
                out=peer.act_batch([obs])
                assert len(out)==1 and out[0] in range(6),(suite,i,n,side,out)
                counts[suite]+=1
    assert len(counts)==5 and all(i==100 for i in counts.values())
    print('Checked initial action for each local partner condition',dict(counts),flush=True)
if __name__=='__main__':main()

