from bench import *
def preview(mod,paths):
    hit=[]
    for p in paths:
        pack=read(p)
        k=core.kitchen(initial(pack['m'],0))
        signs=[]
        for j,tr in enumerate(pack['traces']):
            val=screen(k,tr,mod,j//pack['n'])
            signs.append(int(val))
        data=(pack['j'],pack['name'],pack['scores'],signs)
        hit.append(data)
        if any(signs):print(*data,flush=True)
    print('episodes',sum(len(r[-1])for r in hit),'touched',sum(sum(r[-1])for r in hit))
if __name__=='__main__':
    for name in sys.argv[1].split(','):
        lib=importlib.import_module(name.partition('-')[0])
        lib.MODE=int(name.partition('-')[2]or 0)
        print(name)
        p=sorted(DATA.glob('*-team.dat'),key=lambda p:int(p.name.split('-')[0]))
        if len(sys.argv)>2:p=[q for q in p if q.name.split('-')[1] not in RULES]
        preview(lib,p)
