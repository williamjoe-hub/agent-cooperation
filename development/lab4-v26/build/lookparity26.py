from lab25 import *
sys.path.insert(0,str(R/'variants/atlas/src'))
from parity25 import check
if __name__=='__main__':
    for task in sys.argv[1:]:
        n,epoch,tests=task.split(':')
        m=read(D/'act'/n/'current.json')['config']['m']
        check('lookroom26'if m==9 else'look26',m,n,int(epoch),'look26','Room'if m==9 else'Partner',trials=int(tests))
