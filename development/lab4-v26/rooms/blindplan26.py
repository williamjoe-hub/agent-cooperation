from b26 import *
HOLD_START=83617017
HOLD_N=12
HOLD_JOINT=[f'mate{i}-{v}'for i,v in zip(range(2,8),[96,128,64,96,128,96])]
HOLD_IMIT=[f'mate{i}-0'for i in range(2,8)]
HOLD_OTHER=[f'pg_fire_{i}'for i in range(8)]
HOLD_NEWBC=[f'meteor_{j}_{i}'for j in range(2)for i in range(3)]
HOLD_RULE=list(RULES)
HOLD=HOLD_JOINT+HOLD_OTHER+HOLD_IMIT+HOLD_NEWBC+HOLD_RULE
def run(tag):
    import b26
    guard(4200)
    if tag=='base':source=SRC
    elif os.getenv("PACKED"):
        source=SRC
        assert source==W/"site"
        import chamber26
        assert Path(chamber26.__file__).parent==source
    else:
        # Run a separate entry point for direct inspection to avoid import caching.
        import chamber26
        original=submission.Episode.act
        def active(e,o):
            if e.surface24==9:return chamber26.control(e,o,submission.Episode.prior25)
            return original(e,o)
        submission.Episode.act=active
        source=W/'release/agent'
    out=W/'studies'/'validation'/tag
    out.mkdir(parents=True,exist_ok=True)
    agent=submission.Agent(SRC)
    for n in HOLD:
        f=out/f'9-{n}.json'
        if f.exists():
            d=read(f)
            assert d['seed']==HOLD_START and d['n']==HOLD_N
            continue
        if available()<4200:guard(4200)
        tic=time.perf_counter();cpu=time.process_time()
        r,h=run_one(agent,local26,9,n,HOLD_N,HOLD_START,False)
        r.update(elapsed=round(time.perf_counter()-tic,3),cpu=round(time.process_time()-cpu,3),seed=HOLD_START)
        save(f,r)
        print(tag,n,'done',r['cpu'],flush=True)
if __name__=='__main__':run(sys.argv[1])


