from pathlib import Path
D=Path(__file__).resolve().parent
src=(D/'lane24.py').read_text()
src=src.replace('def decide(', (D/'yieldpoint.py').read_text()+'\n\ndef decide(')
src=src.replace('        e.room_plate24=Plate()','        e.room_plate24=Plate()\n        e.release24=Free()')
src=src.replace('    if side is not None:u=side','    if side is not None:u=side\n    clear=e.release24.resolve(k,z,i,r,type(e).mode)\n    if clear is not None:u=clear')
(D/'active24.py').write_text(src)
src=(D/'evallane.py').read_text().replace('lane24','active24').replace('books(mode)','books(2)')
(D/'evalfree.py').write_text(src)
