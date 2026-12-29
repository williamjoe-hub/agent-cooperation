from landroll26 import *
for j in range(64,96):
    if world(j)%5==1 and j%4 not in (1,3):
        main(argparse.Namespace(name='pilgrim',tag='test-breakwater26+1',n=3,guard=4880,mod=32,offset=j-64,limit=0,groups=[0,2,3,4,5],seed=13861733))

