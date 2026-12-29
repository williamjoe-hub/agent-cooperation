from lab23 import *
s=(P22/'build/replays22.py').read_text(encoding='utf8')
s=s.replace('from lab22','from lab23').replace('v19.json','v22.json').replace('starts22','starts23').replace('release/src','revised/src').replace('(1,2,9,4,7)','(0,1,4,6,9)').replace("7:'瓶颈'","6:'大环',7:'瓶颈'")
s=s[:s.index("    matches=read")]+"""    for suite,idx in [('mix',19),('fresh',17),('fresh',18)]:
        source=[read(R/'logs'/(ver+'-'+suite+'.json')) for ver in ('base','revised')]
        assert [a['archive'] for a in source]==[a['archive']for a in pages]
        offset=70+(idx-10)*5
        mats=[np.array([r['orders']for r in p['rows'][offset+1:offset+5]]) for p in source]
        d=mats[1]-mats[0]
        for j in (np.argmax(d),np.argmin(d)):
            u,v=map(int,np.unravel_index(j,d.shape))
            if d[u,v]==0:continue
            row=source[0]['rows'][offset+1+u]
            out.append(dict(typ='new',idx=idx,name="新图 · "+names[row['family']],i=row['role'],j=v,peer=row['partner'],row=row,spec=source[0]['maps'][idx],counts=[int(a[u,v])for a in mats]))
"""+s[s.index('    return out'):]
s=s[:s.index("        if case['typ']=='pair'")]+"""        if case['typ'] in ('new','bc'):
            spec=case['spec'] if case['typ']=='new' else public()[idx]
"""+s[s.index("            key=row"):]
s=s.replace("freeze(R/'release/src')","freeze(R/'revised/src')")
s=s[:s.index("        save(D/'starts23")]+"""        starts={}
        for case in cases():
            if case['typ']=='pg':continue
            idx=case['idx']
            spec=case['spec'] if case['typ']=='new' else public()[idx]
            if str(idx)not in starts:starts[str(idx)]=Engine(spec).reset(case['row'])
        save(D/'starts23.json',starts)
"""+s[s.index("    elif sys.argv[1]=='combine'"):]
(D/'replays23.py').write_bytes(s.encode())
def label(x):return x.replace('V22-S','V23-R').replace('V19','V22-S')
v=label((P22/'viewer.js').read_text(encoding='utf8')).replace("    : sample.peer==='同版本'","    : ['delivery','balanced','patient'].includes(sample.peer)?'本地规则队友。对比同一起点下，两种分工何时走出拥堵。'\n    : sample.peer==='同版本'").replace("r.peer!=='同版本'&&r.name.includes('多房间')","r.name.includes('新图 · 多房间')")
(R/'viewer.js').write_bytes(v.encode())
(D/'checkviewer23.js').write_bytes((P22/'build/checkviewer22.js').read_bytes())
html=label((P22/'index.html').read_text(encoding='utf8').split('<div id="performance">')[0])
html+='<div id="performance"><div class="panel"><h2>本地对照 &nbsp;·&nbsp; V22-S 与 V23-R</h2><div class="r"><table><thead><tr><th>测试组</th><th>局数</th><th>V22-S</th><th>V23-R</th><th>变化</th></tr></thead><tbody>'
info=read(R/'revised/logs/summary.json')
for k,n in [('fresh','新训练队友'),('mix','混合队友')]:
    for note,z in [('综合',info[k]['b']),('公开图协作',info[k]['public']['cross']),('新图协作',info[k]['new']['cross'])]:
        html+=f"""<tr><td>{n} · {note}</td><td>{z["n"]}</td><td>{z["base"]:.3f}</td><td>{z["v23"]:.3f}</td><td>{z["delta"]:+.3f}</td></tr>"""
html+='''</tbody></table></div><p>两组地图与搭档不同，请在同一行对比。综合分包含自协作。每组复测改动涉及的 448 局，其余 1,472 局沿用相同代码路径的 V23 结果。这里均为本地成绩。</p></div></div>
<footer>回放按结果选取，含进步和退步局，不能用于估计平均分。按空格暂停或播放，左右方向键逐步查看。</footer>
</main>
<script src="data.js"></script><script src="viewer.js"></script>
</html>'''
(R/'index.html').write_bytes(html.encode())

