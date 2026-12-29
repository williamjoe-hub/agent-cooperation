import pickle,zlib,sys
from collections import Counter,defaultdict
from pathlib import Path
def inspect(tag,j,who,n,x):
    with open(f'samples/{tag}/{j:03d}-{who}-{n}.dat','rb')as f:d=pickle.loads(zlib.decompress(f.read()))
    i=x//n;tr=d['traces'][x]
    print(j,who,x,d['scores'],'/'.join(d['layout']['grid']).replace(' ','.'))
    print(i,Counter(row[:6]for row in tr).most_common(3))
    print(' '.join(f'{u}:{r[i]//4}-{r[1-i]//4}:{r[2+i]},{r[3-i]}@{r[4][0]},{r[4][1]}[{r[6]},{r[7]}]'for u,r in enumerate(tr)if u%32==2))
def trouble(d):
    for x,tr in enumerate(d['traces']):
        i=x//d['n']
        j=d['j'];s=d['scores'][x];n=d['n']
        items=Counter(row[2:] [0:4] for row in tr)
        w,v=items.most_common(1)[0]
        queue=Counter((r[i]//4,r[1-i]//4)for r in tr if r[2:6]==w)
        if v>=51:print(j,d['who'],n,x,s,'stalls',v,'in',w,'at',queue.most_common(1)[0])
def stalls(tag):
    for p in sorted((Path('samples')/tag).glob('*.dat')):
        d=pickle.loads(zlib.decompress(p.read_bytes()))
        trouble(d)
if __name__=='__main__':
    if len(sys.argv)==2:stalls(sys.argv[1])
    else:
        tag,j,who,n,x=sys.argv[1:]
        inspect(tag,int(j),who,int(n),int(x))
