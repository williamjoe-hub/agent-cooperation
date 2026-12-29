from gatedstudy import *
from wide25 import lines
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--start',type=int,default=0);parser.add_argument('--stop',type=int,default=50)
    parser.add_argument('--which',default='')
    parser.add_argument('--tags',default='')
    parser.add_argument('--cap',type=int,default=610000)
    parser.add_argument('--gap',type=int,default=3)
    a=parser.parse_args()
    dst=WORK/(a.name+'.json')
    meta=json.loads(dst.read_text())if dst.exists()else {}
    ids=range(a.start,a.stop)if not a.which else list(map(int,a.which.split(',')))
    for j in ids:
        if j%5==4:continue
        power()
        k,row,spec,p,b=development(j)
        for setting,name in lines(k).items():
            if a.tags and name not in a.tags.split(','):continue
            tag=f'{j}_{name}'
            if tag in meta:continue
            cfg=(4,2,23,0,4)
            v=test(j,name,setting,k,row,b,cfg,a.cap,a.gap)
            meta[tag]=v
            dst.write_text(json.dumps(meta))
        print('completed',j,mem(),flush=True)

