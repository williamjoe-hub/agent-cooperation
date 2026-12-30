from meta30 import *
for tag in ['prefix30','prefix_starts']:
 with np.load(tag+'.npz') as data:
  q=collections.defaultdict(set)
  for (s,t),cmd in zip(data['starts'].tolist(),data['commands']):
    moves=[divmod(c,6)for c in bytes(cmd[:30])]
    z=tuple(p if next((a[j]for a in moves if a[j]!=4),4)==5 else -(p//4)for j,p in enumerate((s,t)))
    q[z].add(bytes(cmd))
  print(tag,len(q),'multi',collections.Counter(map(len,q.values())),'choices',len(set().union(*q.values())))
