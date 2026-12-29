import json,sys
from baseline import D, FAM, kitchen,initial,step,encode
from duals import estimate
def get(m):
    r=json.loads(next((D/'records').glob('*_'+str(m)+'.json')).read_text())
    k=kitchen(initial(r['spec'],0))
    starts=[tuple(z[:4])+(tuple(z[4]),())for z in r['starts']]
    moves=[tuple(map(lambda x:divmod(x,6),p))for p in r['path']]
    return r,k,starts,moves
if __name__=='__main__':
    m=int(sys.argv[1])
    i=int(sys.argv[2]) if len(sys.argv)>2 else 0
    r,k,starts,moves=get(m)
    print('\n'.join(r['spec']['grid']))
    vals,gain,w,cost,it=estimate(k)
    print('meal',vals['meal'],'est',400/vals['meal'],'wt',w,'hot',[vals['hot',c]for c in k.pots],'pots',[vals[c]for c in k.pots])
    z=starts[i]
    num=0
    flag=lambda x:f'{x//4%k.w}{x//4//k.w}'
    hand={1:'-',3:'O',5:'B',9:'S'}
    last=[0,0]
    for t,(a,b) in enumerate(moves[i][:160]):
        v,d=step(k,z,a,b)
        num+=d
        if a==5 or b==5:
            out=[]
            for j,act in enumerate([a,b]):
                q=z[j]//4+(-k.w,k.w,1,-1)[z[j]%4]
                goal=r['spec']['grid'][q//k.w][q%k.w]
                gg=gain[z[j],z[j+2]][0][0]
                if act==5:
                    msg=f'{t+1-last[j]:2d} {flag(z[j])} {goal}{q%k.w}{q//k.w} {hand[z[j+2]]}>{hand[v[j+2]]}({gg:.1f})'
                    last[j]=t+1
                else:msg=f'{flag(z[j])} {hand[z[j+2]]}'
                out.append(msg.ljust(19))
            print(f'{t+1:3} {out[0]} {out[1]} {v[4]} {num} {v[5]}')
        z=v

