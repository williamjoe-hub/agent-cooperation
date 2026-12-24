from pathlib import Path
import sys,json
D=Path(__file__).resolve().parent
for tag in sys.argv[1:]:
    d=[json.load(open(x)) for x in sorted(D.glob(tag+'-*.json'))]
    if not d: continue
    print(tag, 'modes',[r["mode"] for r in d[0]['rows']])
    for key in ['idx','name',None]:
        for x in sorted(set(r.get(key) for r in d)):
            q=[r['rows'] for r in d if r.get(key)==x]
            results=[[u for r in q for u in r[m]['orders']] for m in range(len(q[0]))]
            print(x,len(results[0]),*[sum(r) for r in results])
            if key is None:
                for scores in results[1:]:
                    d1=[x-y for x,y in zip(scores,results[0])]
                    print(sum(d1),round(sum(d1)/len(d1),3),sum(x>0 for x in d1),sum(x<0 for x in d1),sum(x==0 for x in d1))
