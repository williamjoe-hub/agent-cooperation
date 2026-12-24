from lab19 import *
def generate_policy(src):
    for name in ('branch15','replan14','joint11','work_self','transfer8'):
        f=name+'.py'
        s=(R/'base'/f).read_text()
        s=s.replace('choice = [None]','choice=[None]').replace('choice=[None]','class Policy(list):pass\n    choice=Policy([None]);choice.ptr=ptr')
        if name!='transfer8':
            s=s.replace('    end=len(ids)','    missing={}\n    end=len(ids)').replace('        j=ids.get(z,end)','        j=ids.get(z,end)\n        if j==end:missing[len(links)]=z').replace('choice.ptr=ptr','choice.ptr=ptr;choice.missing=missing')
        (src/f).write_bytes(s.encode())
    s=(R/'base/compose18.py').read_text().replace('from branch15 import Team as Prior, canon','from compose18 import Team as Prior\nfrom branch15 import canon')
    a=s.index('    index={};adj')
    b=s.index('    edges=[];start')
    s=s[:a]+'''    index={};adj=[];pool=[]
    for ids,links,times,choice,end in tables(k):
        if len(choice)<2:continue
        nodes=[]
        for z in ids:
            u,rev=key(C,z)
            n=index.get(u)
            if n is None:
                n=index[u]=len(adj)
                adj.append({})
            nodes.append((n,rev))
        pool.append((nodes,links,choice))
    # Include actions omitted by the individual solvers, and connect boundary states
    # when another search has already solved them.
    for nodes,links,choice in pool:
        missing=getattr(choice,'missing',{})
        for row,(lo,hi) in enumerate(zip(choice.ptr,choice.ptr[1:]+[len(links)])):
            a,left=nodes[row];mapping=adj[a]
            for e in range(lo,hi):
                rec=links[e]
                j,inc,path=rec[:3]
                if not path:continue
                if j>=len(nodes):
                    if e not in missing:continue
                    state,right=key(C,missing[e])
                    b=index.get(state)
                    if b is None:continue
                else:
                    b,right=nodes[j]
                if b in mapping and len(mapping[b][1])<=len(path):continue
                if left:path=tuple((v,u)for u,v in path)
                mapping[b]=(inc,path,left^right^bool(len(rec)==4 and rec[3]))
    '''+s[b:].lstrip()
    (src/'compose19.py').write_bytes(s.replace('if t==19','if t==21').replace('and eligible(self.k):','and eligible(self.k) and area(self.k) in (1,2):').encode())
if __name__=='__main__':generate_policy(R/'src')


