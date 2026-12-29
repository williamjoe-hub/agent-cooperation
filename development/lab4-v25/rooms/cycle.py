"""Event list with handoff intervals and stalls, both roles in our frame."""
from drive import *
def analyze(tag,mode,name,limit,seeds):
    out,trs=source(name,tag,mode)
    print(name,mode,out['orders'])
    if not seeds:seeds=[j for j,x in enumerate(out['orders'])if x<=limit][:5]
    for j in seeds:
        trace=trs[j]
        last=0;events=[];held=Counter()
        for t,line in enumerate(trace):
            nxt=trace[t+1]if t<399 else line
            s,b,h,g,p,it,u,v,d=line[:9]
            held[b//4,g]+=1
            for ix in (0,1):
                hand=line[2+ix]
                if hand==nxt[2+ix]and not (d and hand==9):continue
                target=brigade24.face(line[ix])
                tag='*'if ix else ''
                msg=f'{tag}{t}:{target}'+('+'if hand==1 else '-'if target not in(9,17,61,32,6)else '')
                if ix==0:
                    (owner,count),=held.most_common(1)
                    if t-last>18:msg+=f'({t-last}q{owner[0]}/{owner[1]}x{count})'
                    last=t;held.clear()
                events.append(msg)
        if held:
            (owner,count),=held.most_common(1)
            events.append(f'END{399-last}q{owner[0]}/{owner[1]}x{count}')
        print(j,*events)
if __name__=='__main__':
    analyze(*sys.argv[1:4],int(sys.argv[4]),list(map(int,sys.argv[5:])))
