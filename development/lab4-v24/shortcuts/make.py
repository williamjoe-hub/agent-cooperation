from pathlib import Path
import json,sys
R=Path(__file__).parent.parent.resolve()
M=json.loads((R/'public-maps.json').read_text())
def board(m,which=0):
    g=M[m]['grid']
    cabinets={1:[12],7:[31,49],9:[12,21,30,14,23,41]}[m]
    if m==7 and which==1:cabinets.insert(1,40)
    return ' '.join(map(str,[m,len(g[0]),len(g),*(''.join(z).replace(' ','.') for z in g),len(cabinets),*cabinets]))
if __name__=='__main__':
    for m in (1,7,9):
        Path(f'test{m}.in').write_text(board(m)+'\n')
    Path('test7b.in').write_text(board(7,1)+'\n')
