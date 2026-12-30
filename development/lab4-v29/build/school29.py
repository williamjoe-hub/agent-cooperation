"""Generate the mixed-partner task learner from the paired PPO reference."""
from pathlib import Path
wd=Path(__file__).resolve().parent
def derive(src,dest,changes):
    data=(wd/src).read_text('utf-8')
    for prev,new in changes:
        assert prev in data,prev
        data=data.replace(prev,new)
    (wd/dest).write_text(data,encoding='utf-8')
derive('history29.hpp','school29.hpp',[
    ('#endif\nconstexpr int NX29','#endif\n#include "mentors26.h"\nconstexpr int NX29'),
    ('peers[q].sample(z,t,temps[b],j,streams[i][t])','mixed26(q,z,t,temps[b],j,streams[i][t])'),
])
derive('assist29.py','lesson29.py',[
    ("import train27 as tr","import train27 as tr\nimport class26 as students\nfrom traverse27 import courses"),
    ("if peer.startswith('mix'):","if peer.startswith('stu'):return students.location(m,peer)\n    if peer.startswith('mix'):"),
    ("if option=='even':result=","if option=='academy':result=students.group(m,'school')*8+regular+older[::2]+experts[::3]\n    elif option=='study':result=students.group(m,'school')*4+regular+older[::2]+experts[::2]\n    elif option=='even':result="),
    ("'room29.dll' if m==9 else 'snap29.dll'","'studyroom29.dll' if m==9 else 'studyhall29.dll'"),
    ("starts=tr.setup(dll,m,actors)",'''peers=[p for p in actors if p.startswith('stu')]
    assert peers==actors[:len(peers)]
    starts=tr.setup(dll,m,actors[len(peers):])
    from dynamics import initial
    from core import kitchen
    obs=initial(public()[m],45);k=kitchen(obs);l=np.array(obs['objects']).size
    costs=np.full((4*l,l),99,'i');cmd=np.full_like(costs,4)
    for spot in list(k.onions)+list(k.plates)+list(k.goals)+list(k.counters)+list(k.pots):
        for s,t in k.dist[spot].items():costs[s,spot]=t;cmd[s,spot]=k.first[spot][s]
    ids=np.concatenate([costs.ravel(),cmd.ravel(),[k.relay.get(c,-1)for c in range(l)],[int(s in k.feed)for s in range(4*l)],[int(k.ring),int(bool(k.bridge))]]).astype('i')
    w=courses(peers)
    dll.course26.argtypes=[I,U,U];dll.course26.restype=None
    dll.course26(len(peers),w.ctypes.data,ids.ctypes.data)'''),
    ("BUILD/'history29.hpp',Path(__file__)","BUILD/'school29.hpp',BUILD/'school29.py',OLDB/'traverse27.py',D26/'act/mentors26.h',Path(__file__)"),
])
