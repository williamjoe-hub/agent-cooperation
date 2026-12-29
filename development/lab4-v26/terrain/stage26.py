"""Run confirmation blocks once all their controls are present."""
from trial_final26 import *
from review26 import save

def pending(jobs,peers):
    if jobs=='probes':
        p=D/'audit'/'probes26.json'
        if not p.exists():return ['probe panel']
        idx=json.loads(p.read_bytes())['ids']
    else:idx=ranges(jobs)
    return [j for j in idx if not all(samplefile(j,partner(j,w),1,'v25').exists() for w in peers.split(','))]

def stage(include_probe=False):
    queue=[('192:256','coach1,blind5'),('192:224','pro'),('224:256','adjusted')]
    if include_probe:queue.append(('probes','coach,coach2,blind3'))
    ready=True
    for jobs,keys in queue:
        missing=pending(jobs,keys)
        if missing:
            ready=False
            print('pending',jobs,keys,len(missing),'cases',missing[:2],flush=True)
            continue
        work(jobs,keys,1)
        purge()
    save(TAG,partial=not (ready and include_probe))
    return ready
if __name__=='__main__':stage('probes'in sys.argv)

