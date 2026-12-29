"""Combine the shelf, two-sided dispenser approach and sparse response."""
from pathlib import Path
D=Path(__file__).resolve().parent
src=(D/'passage24.py').read_text(encoding='utf8')
plate='class Plate:'+(D/'plate24.py').read_text(encoding='utf8').split('class Plate:')[1].split('def choose(')[0]
plate=plate.replace('move(self,k,z,i,r,mode)','move(self,k,z,i,r)').replace('(4 if mode<4 else 8)','4')
plate=plate.replace('            if b==52 and s%4==1 and mode in (1,4,7):return 3\n','').replace('            if b not in (52,51) and mode>=6:return 2\n','')
plate=plate.replace('if p%9<=2 and mode in (2,3):','if p%9<=2:')
plate=plate.replace(';self.ready=0','')
src=src.replace('def decide(',plate+'\ndef decide(')
src=src.replace('        e.room_r24=Belief()','        e.room_r24=Belief()\n        e.room_plate24=Plate()')
src=src.replace('    predictor,coef=','    side=e.room_plate24.move(k,z,i,r)\n    predictor,coef=')
src=src.replace('    u=e.room_gap24.resolve(k,z,i,r)','    u=e.room_gap24.resolve(k,z,i,r)\n    if side is not None:u=side')
src=src.replace('    if n<4 or r.stall','    if n<4 or r.stall')
src=src.replace('    if best-max(t.cum[:3])<2.4:','    if min(r.mistake)<2 or best-max(t.cum[:3])<2.4:')
src=src.replace('        self.used=0\n','').replace('        self.missed=0\n','')
src=src.replace('        self.near=0.\n','').replace('        self.far=0.\n','').replace('        self.near=.95*self.near+(b//4%9<=2)\n','').replace('        self.far=.95*self.far+(b//4%9>=5)\n','')
src=src.replace('class Plate:\n','\nclass Plate:\n    """Approach from above to let a plate carrier exit toward the left."""\n')
src=src.replace('class Supply:\n','\nclass Supply:\n    """Batch ingredients through the divider when the other cook leaves the lane."""\n')
src=src.replace('class Gap:\n','class Gap:\n    """Take a plate while the other player passes the single-tile doorway."""\n')
(D/'lane24.py').write_text(src,encoding='utf8')
