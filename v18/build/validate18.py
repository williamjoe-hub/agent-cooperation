"""Rescore the revision with all seven fixed peer panels. Reuse frozen V17 reference episodes."""
from lab18 import *
import subprocess
import importlib
def run(job):
    mod,idx,g=job
    test=importlib.import_module(mod)
    return test.test((18,idx,g))
if __name__=='__main__':
    out=D/'validation'
    script=[sys.executable,'-E','-B']
    subprocess.run(script+[str(D/'checkpg18.py'),'18'],check=True)
    sig=freeze(R/'src')
    jobs=[]
    inputs=[('repeat18','trial-',1),('other18','outside-',3),('blind18','blind-',5),('reserve18','reserve-',7)]
    for mod,tag,trial in inputs:
        ck=importlib.import_module(mod)
        jobs.extend([(mod,idx,g) for idx in ck.BOARDS for g in (range(7,11) if trial==7 else (trial,trial+1))])
    with ProcessPoolExecutor(6)as pool:
        rows=list(pool.map(run,jobs))
    for mod,tag,trial in inputs:
        data=[r for job,r in zip(jobs,rows)if job[0]==mod]
        assert sig==freeze(R/'src')
        save(out/(tag+'v18.json'),dict(archive=sig,rows=data,script=sha(D/(mod+'.py'))))
        subprocess.run(script+[str(D/(mod+'.py')),'stats'],check=True)
