from prune25 import *
import prune25 as pr
if __name__=='__main__':
    use={0:'k1',1:'o',2:'s',5:'s',6:'s',8:'known',10:'known',15:'o',16:'k3',18:'p',21:'known',22:'k1'}
    records=[]
    for name in sys.argv[1:]:
        cfg=tuple(map(int,name.split(',')))
        pr.cfg=cfg
        for j,v in use.items():
            power()
            r=oracle(j,v,'solve25',700000,ticks=(0,12,20,27))
            records.append(dict(cfg=cfg,**r))
            (WORK/'factors25.json').write_text(json.dumps(records))

