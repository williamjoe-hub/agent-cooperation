from bench import *
import circuit24
def main():
    for mode in range(5):
        circuit24.MODE=mode
        rows=[]
        for p in DATA.glob('*team.dat'):
            if int(p.name.split('-')[0])>=int(sys.argv[1]):continue
            pack=read(p)
            k=core.kitchen(initial(pack['m'],0))
            if not circuit24.eligible(k):continue
            for v,tr in enumerate(pack['traces']):
                i=v//pack['n'];earliest=401;count=0;born=False
                r=circuit24.History()
                for t,x in enumerate(tr):
                    if x[9]:continue
                    if not born:born=True;continue
                    r.see(k,x[:6],i)
                    if r.active:
                        earliest=min(earliest,t)
                        count+=1
                    r.a=x[6]
                key='rule'if pack['name']in RULES else 'PG'if pack['name']=='adjusted'else 'BC'
                rows.append((key,earliest,count))
        for name in ['rule','BC','PG']:
            data=[(a,b)for key,a,b in rows if key==name]
            print(mode,name,len(data),sum(b>0 for a,b in data),round(np.mean([a for a,b in data if b]),1)if any(b for a,b in data)else None,round(np.mean([b for a,b in data]),1),flush=True)
if __name__=='__main__':main()
