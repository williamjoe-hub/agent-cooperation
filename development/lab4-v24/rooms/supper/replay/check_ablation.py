"""Verify the post-selection choose-only ablation against the frozen comparison vectors."""
from pathlib import Path
import zipfile,json,hashlib
ROOT=Path(__file__).resolve().parent
def sha(b):
    return hashlib.sha256(b).hexdigest()
def main():
    files=json.loads((ROOT/'ablation-hashes.json').read_bytes())
    for f,h in files.items():
        assert sha((ROOT/f).read_bytes())==h
    setup=json.loads((ROOT.parent/'protocol.json').read_bytes())
    with zipfile.ZipFile(ROOT/'scores.zip')as first,zipfile.ZipFile(ROOT/'ablation.zip')as extra:
        assert first.testzip() is extra.testzip() is None
        def verify(f,h):
            source=first if f.startswith('postcard/')else extra
            b=source.read(f)
            assert sha(b)==h
            return json.loads(b)
        totals=[0]*4;count=0
        for group in ('reserve','holdwarm','sampled','rules','direct','pose','distance','garden','check'):
            data=json.loads(extra.read('subtotal/ablation-'+group+'.json'))
            summary=data['summary']
            vectors=[[] for _ in range(4)]
            for name,expected in data['peers'].items():
                scores=[]
                for j,mode in enumerate(('base','delta','supper','nominal-raw-0')):
                    f=('subtotal/' if j==3 else 'postcard/')+name+'-'+mode+'.json'
                    item=verify(f,data['files'][f])
                    assert item['roles']==[0,1]and item['seeds']==[setup['initial']+i*setup['stride']for i in range(setup['episodes_per_role'])]
                    vals=item['orders']
                    assert len(vals)==2*len(item['seeds'])
                    scores.append(sum(vals));vectors[j].extend(vals)
                assert scores==expected
            orders=[sum(v)for v in vectors]
            n=len(vectors[0]);zero=[v.count(0) for v in vectors]
            assert (orders,n,zero)==(summary['orders'],summary['n'],summary['zero'])
            for j in range(3):
                diff=[b-a for a,b in zip(vectors[j],vectors[3])]
                verdict=summary['diff_3_'+str(j)]
                assert (sum(d>0 for d in diff),sum(d==0 for d in diff),sum(d<0 for d in diff))==(verdict['win'],verdict['tie'],verdict['loss'])
            if group in ('reserve','holdwarm','sampled','rules'):
                totals=[a+b for a,b in zip(totals,orders)];count+=n
            print(group,n,orders,zero)
        print('verified',count,totals)
if __name__=='__main__':main()

