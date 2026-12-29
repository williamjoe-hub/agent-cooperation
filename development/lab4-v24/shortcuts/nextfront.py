from frontfill import *
def future(extra=(),exclude=()):
    k=env(7)
    sch=schedules()
    for x in extra:
        d=readtrail(x)
        if d[0]!=15:continue
        _,t,f,e=normalize_row(d)
        _,_,a=e[0];tb,_,b=next(q for q in e if q[1]==1)
        sch.append((f,a,b,400-t,tb-1+400-t))
    known=upper(sch)
    unknown=[(u,v)for u in k.moves for v in k.moves if u//4!=v//4 and (u,v)not in known]
    print('upper',len(known))
    for a,b in itertools.product((79,187),repeat=2):
        da,db=coord.distance(k,a),coord.distance(k,b)
        pairs=collections.Counter((da[s],db[t])for s,t in unknown)
        front=[(i,j)for i,j in pairs if not any(l<=i and r<=j and (l,r)!=(i,j)for l,r in pairs)]
        print(a,b,[(x,pairs[x])for x in sorted(front)])
        yield from ((a,b,i,j)for i,j in front)
if __name__=='__main__':
    rows=list(future(sys.argv[2:]))
    name=sys.argv[1]
    Path(name+'.front').write_text(str(len(rows))+'\n'+'\n'.join(' '.join(map(str,r))for r in rows)+'\n')
    p=Path('front.cpp').read_text()
    i=p.index('    const int patterns[][4]=')
    j=p.index('    for(auto &ord:patterns)',i)
    p=p[:i]+'''    int nPatterns=0;cin>>nPatterns;
    vector<array<int,4>>patterns(nPatterns);
    for(auto&ord:patterns)for(auto&v:ord)cin>>v;
'''+p[j:]
    Path('phase.cpp').write_text(p)
