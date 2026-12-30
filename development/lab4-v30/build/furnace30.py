"""Exact event scheduling on the public multiroom map with directed transport stages."""
from setup30 import *
sys.path.insert(0,str(P/'opens30'))
import search30 as solve
def orient(m,flags):
    def restriction(k,s,c,h):
        x=s//4%k.w;wall=c%k.w
        if wall==3:return (h,0) if x==2 else (0,h) if x==4 else (0,0)
        if wall==5:return (h,0) if x==4 else (0,h) if x==6 else (0,0)
        return h,h
    return restriction
def run(layouts):
    solve.orient=orient
    os.environ.update(BANK_HELD='5',BANK_FOOD='4',BANK_DISH='2',BANK_RAW='0',BANK_PATH='0')
    for layout in layouts:
        budget(5040)
        try:
            res=solve.solve(9,layout,lag=2,gap=7,dish=2,flags=37,limit=min(4,len(layout.split(','))),cap=5020000,solver='bank30',food=4,early=23,eps=6)
        except AssertionError as e:
            if str(e)=='memory busy':budget(5450);continue
            raise
        if res:print(res['geo'],res['best'],'hits',res['wins'])
if __name__=='__main__':run(sys.argv[1:] or ['31o,32o,33o','31o,32o,33o,51O','31o,32o,33o,51O,52O','31o,32o,33o,34o,51O'])
