"""Standalone development collection for model rollout and replay."""
from baseline import *
from witness import stripped
import pickle
if __name__=='__main__':
    split,n,*fs=sys.argv[1:]
    for f,m in maps(split,int(n),fs or FAM):
        if (D/'records'/f'{f}_{m}.json').exists() and (f=='handoff' or (D/'witness'/f'{m}.bin').exists()):continue
        while avail()<1200:time.sleep(10)
        calc(f,m)
        if f!='handoff':
            k=kitchen(initial(generate(f,m),0))
            t=time.perf_counter()
            gr=stripped(k)
            with (D/'witness'/f'{m}.bin').open('wb')as out:pickle.dump(gr,out,protocol=4)
            print(m,'states',len(gr),'links',sum(map(len,gr.values())),'collect',round(time.perf_counter()-t,3),'mem',mem(),flush=True)
            del gr,k
        clean()
        if mem()[0]>390 or mem()[1]>440:break

