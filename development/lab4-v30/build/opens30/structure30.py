from check30 import *

def flow(name):
    k,board=spec(7)
    stats=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    for poses,cmd,d in readrows(name):
        z=(*poses[0],1,1,(23,23),())
        passages=collections.Counter();steps=[];empty=set();loc=[[],[]];maxplate=0;maxfood=0;n=[0,0]
        for t,c in enumerate(cmd,1):
            moves=divmod(ord(c)-48,6); after,r=step(k,z,*moves)
            for j,b in enumerate(moves):
                if b==5:
                    a=z[j];w=k.w;f=(a//4+(-w,w,1,-1)[a%4]);station=PUBLIC[7]['grid'][f//w][f%w]
                    if station=='P' and z[2+j]==5:n[k.pots.index(f)]+=1
                    if station=='W':
                        way={1:'-',3:'o',5:'p',9:'s'}
                        cell=f'{f%w}{f//w}'
                        passages[f'{way[z[2+j]]}{cell}({a//4%w}){way[after[2+j]]}']+=1
                        loc[j].append((t,f'{way[z[2+j]]}{cell}({a//4%w}){way[after[2+j]]}'))
            steps.append(tuple((c,h)for c,h in after[5]))
            hand=collections.Counter([*after[2:4],*(h for c,h in after[5])])
            maxfood=max(maxfood,hand[3]);maxplate=max(maxplate,hand[5])
            z=after
        stats[d]['counts'][tuple(sorted(passages.items()))]+=len(poses)
        stats[d]['peak'][(maxfood,maxplate,max(map(len,steps)),tuple(n))]+=len(poses)
        stats[d]['used'].update(set(steps))
    for d in sorted(stats):
        print('d',d,stats[d]['peak'].most_common(10))
        for count,val in stats[d]['counts'].most_common(1):print(val,' '.join(f'{k}:{v}' for k,v in count))
        print('used',[(k,v)for k,v in stats[d]['used'].most_common()if len(k)>3])
flow(next(HERE.glob('m7_43ps-44s-45op-20o_2_9*4122261*.json')))

