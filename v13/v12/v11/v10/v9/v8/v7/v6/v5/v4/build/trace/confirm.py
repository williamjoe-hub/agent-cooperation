"""Retest nested guard. A new action cannot arise unless the broader guard first diverges."""
from test_guard import OUT,run,report,ProcessPoolExecutor,json
if __name__=="__main__":
    full=[]
    with ProcessPoolExecutor(2) as pool:
        for path in sorted(OUT.glob("narrow-*.json")):
            data=json.loads(path.read_bytes())
            rows=data["rows"]
            jobs=[(data["index"],data["group"],r['idx'],[2]) for r in rows if r["triggers"][2]]
            modified={r["idx"]:r for r in pool.map(run,jobs)}
            for r in rows:
                cand=modified.get(r["idx"])
                r["orders"]= [r["orders"][0],cand["orders"][0] if cand else r["orders"][0]]
                r["triggers"]=[[],cand["triggers"][0] if cand else []]
            full.extend(rows)
            print(path.name,report(rows,(-1,2)),[(r["idx"],r["orders"],r["triggers"][1]) for r in rows if r["triggers"][1]],flush=True)
    summary={g:report([r for r in full if r["group"]==g],(-1,2)) for g in ("original","new")}
    print(summary)
    (OUT/"guard-near.json").write_text(json.dumps(dict(summary=summary,rows=full),indent=2))
