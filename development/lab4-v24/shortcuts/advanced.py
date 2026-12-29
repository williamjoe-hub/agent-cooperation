from frontfill import *
from bundle import m7_entries,minimize,export
def normalize_list(source):
    n,t,f,e=normalize_row(readtrail(source))
    p=Path('norm_'+Path(source).name)
    p.write_text(f'{n} {t} {f} '+' '.join(','.join(map(str,r))for r in e)+'\n')
    return p
def extra_entries(sources):
    rows=[unpacked(7,x)[0]for x in Path('plans7.txt').read_text().splitlines()]
    return rows+m7_entries([normalize_list(x)for x in sources])
if __name__=='__main__':
    rows=minimize(extra_entries(sys.argv[1:]))
    right=[unpacked(9,x)[0]for x in Path('plans9.txt').read_text().splitlines()]
    export('advanced.npz',{7:rows,9:right})
    Path('advanced7.txt').write_text('\n'.join(packed(7,r)for r in rows)+'\n')
