from bench24 import *
from input22 import makeboard,makepool
def board(spec):
    k=kitchen(initial(spec,1))
    text=makeboard(spec).splitlines()
    text[len(spec['grid'])+2]+=' '+' '.join(str(k.relay[c])for c in k.bridge)
    return '\n'.join(text)+'\n'
if __name__=='__main__':
    (D/'ferry_pool.in').write_text(makepool()+'\n',encoding='utf8')
    (D/'ferry8.in').write_text(board(public()[8]),encoding='utf8')
    for j in range(16):
        (D/f'ferryh{j}.in').write_text(board(generate('handoff',923461+j)),encoding='utf8')

