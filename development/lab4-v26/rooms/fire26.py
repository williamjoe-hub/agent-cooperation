from b26 import *
import contextlib
sys.path.insert(0,str(W.parents[1]/'lab4-v12/build/drift12'))
import probe,fixed,adjust
probe.TAGS={9:SRC};probe.R=W.parent
fixed.maps=adjust.maps=public
AUX=[(32,20,16,14,64),(37,29,19,17,80),(42,22,18,23,72),(33,21,24,12,80),(39,34,21,16,96),(30,24,17,25,72),(40,33,18,16,64),(38,30,20,20,80),(43,27,15,17,72),(35,26,20,15,96),(33,22,20,19,80),(36,25,18,10,80)]
def generate_actor(i):
    folder=W/'stockroom'/f'fire_{i}';folder.mkdir(parents=True,exist_ok=True)
    fixed.D=adjust.D=folder
    fixed.N,fixed.EPOCHS,adjust.N,adjust.UPDATES,fixed.W=AUX[i]
    a=643572701+i*823741;b=761208431+i*1520149
    start=time.perf_counter();cpu=time.process_time()
    guard(4200)
    if not (folder/'rl9.json').exists():
        with (folder/'training.txt').open('w',encoding='utf8')as log,contextlib.redirect_stdout(log):
            fixed.train(9,a)
            guard(4200)
            adjust.fit(9,b)
        save(folder/'provenance.json',dict(AUX=AUX[i],seed=[a,b],version=sha(__file__),teacher=sha(fixed.__file__),adjust=sha(adjust.__file__),cpu=time.process_time()-cpu,elapsed=time.perf_counter()-start))
    assert sha(folder/'rl9.npz')==read(folder/'rl9.json')['archive']
    print('fire',i,read(folder/'provenance.json')['cpu'],flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):generate_actor(i)


