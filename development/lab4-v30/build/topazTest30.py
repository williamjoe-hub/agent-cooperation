def install(submission,args):
    import sys,os,numpy as np
    from pathlib import Path
    from functools import lru_cache
    sys.path.insert(0,os.path.dirname(submission.__file__))
    import router27
    assert Path(router27.__file__).parent==Path(submission.__file__).parent
    original=router27.model
    dest=Path(__file__).resolve().parents[1]/'nets'/'citrine'
    net=router27.load(dest/('net'+args[0]+'.npz'))
    raw=original(7)
    strength=float(args[1])
    tuned=tuple(a+np.float32(strength)*(b-a)for a,b in zip(raw,net))
    router27.model=lambda m:tuned if m==7 else original(m)

