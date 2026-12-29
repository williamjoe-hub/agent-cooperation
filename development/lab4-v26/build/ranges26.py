"""Fixed 24 multiroom layouts for policy fault diagnosis before final evaluation."""
from lab25 import *
import landroll26 as panel
from relaymates import work
from argparse import Namespace,ArgumentParser
def world(j):return 709+j*5
def peer(j):return 71+(j*5+j//5)%11
def train(args):
    for j in range(args.offset,24,args.mod):
        config=Namespace(n=(20,24,20,16)[j%4],epochs=3,lr=(.00123,.00163,.00152,.00172)[j%4],
            pretrain=(8,16,13,19,23)[j%5],steps=96,width=(64,80,64,56)[j%4],guard=args.guard)
        work(world(j),peer(j),config)
def study(args):
    panel.world=world;panel.peer=peer
    panel.sets['heath']=(0,24)
    args.name='heath';args.limit=0
    panel.main(args)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('tag');p.add_argument('--groups',nargs='+',type=int,default=[0,2,3,4,5])
    for key,v in dict(seed=2751827,n=4,guard=5220,mod=1,offset=0).items():p.add_argument('--'+key,type=int,default=v)
    args=p.parse_args()
    if args.tag=='actors':train(args)
    else:study(args)
