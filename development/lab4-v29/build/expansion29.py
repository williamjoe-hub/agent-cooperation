"""Search combinations of public transfer locations. All starts from the geometry are included."""
from exhaust29 import *
def many(board,goal,core,near,options,mode=2,cap=3900000):
    k=kitchen(initial(public()[board],1))
    for base in core.split():
        for xy in near.split():
            loc=int(xy[0])+k.w*int(xy[1])
            if loc not in k.counters or xy in base:continue
            for goods in options.split():
                geo=base+','+xy+goods
                solve(board,geo,goal,mode,9,cap,3)
def run(group):
    if group==0:
        many(5,13,"66o,50s,26p 66o,50s,40s","40 60 70 76 46 26 84 30 01 16 83 05","o p s")
    if group==1:
        many(5,13,"66o,50s","40 60 70 76 46 36 26 84 30 01 16 83 05","ops")
        many(5,13,"66op,50s","40 46 26 76 60","op os ps")
    if group==2:
        many(7,15,"43os,45p,44s","20 01 10 30 44 11 50 02 15 16","o p")
        many(7,15,"43s,45p,20o","44 10 01 30 03 04 05 26","s p o")
    if group==3:
        many(7,15,"43ps,45p","20 01 10 30 44 50 02 16 03 04 05 26","op os")
    if group==4:
        many(6,17,"24os,34o 24ops,34o","23 46 43 33 03 02 40 50 36 65","p s o")
    if group==5:
        many(5,13,"66o,50s,26p 66o,50s,40s","60 70 76 46 26 40 30","op os ps")
if __name__=='__main__':
    for group in sys.argv[1:]:run(int(group))

