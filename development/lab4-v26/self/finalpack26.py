from fastpack26 import *
import hashlib
def build():
    root=prepare('swift','prepack','aurora26.py')
    s=(root/'selfanchor26.py').read_text()
    s=s.replace('    paths = proposals(k)\n','    direct = choices(k)\n    paths = proposals(k, direct)\n')
    s=s.replace("collection(k)['reachp']", "collection(k, direct)['reachp']")
    s=s.replace("    if multi:\n        shared =",'''    if size >= 9:
        # A very open set of station faces multiplies the joint state count.
        # Permit only the two-shelf route when both pots have alternative sides.
        if size == 9 and multi and all(counts[p] > 1 for p in k.pots):
            add('pair_os', 495000)
        return tuple(selected)
    if multi:
        shared =''')
    s=s.replace("if t < 35 or not getattr(self, 'future', None):","if t < 35:")
    s=s.replace("def process(graph, t):","def process(graph, t):\n    \"\"\"Advance the map-only opening search with a fixed per-turn budget.\"\"\"")
    s=s.replace("    if not entries or any(not sizes[c] for c, _ in entries):","    if not entries or any(not sizes[c] for c, _ in entries):")
    s=s.replace("    entries = paths['pair_oos']", "    # Split ingredient deliveries by pot, retaining a complementary soup pass.\n    entries = paths['pair_oos']")
    assert 'collection(k)'not in s and 'proposals(k)' not in s
    (root/'selfanchor26.py').write_text(s,encoding='utf-8',newline='\n')
    dest=WORK/'release26b'
    dest.mkdir(exist_ok=True)
    print('frozen:')
    for f in root.iterdir():
        if f.is_file():
            data=f.read_bytes()
            if f.suffix=='.py':compile(data,f.name,'exec')
            if (dest/f.name).is_file():assert (dest/f.name).read_bytes()==data
            write(dest,f.name,data)
    check_package(dest,'checkb')
if __name__=='__main__':build()

