"""Produce a comparison from the original paired logs, validating provenance and resources."""
from setup30 import *
import zipfile
SUITES=['harbor','saffron','cedar','opal']
GROUPS={'overall':'综合','self':'已知图自协作','cross':'已知图陌生队友','transfer':'新图迁移','public_learned':'已知图学习型队友','new_learned':'新图学习型队友','new_self':'新图自协作','new_multiroom':'新图多房间','new_bottleneck':'新图瓶颈','new_open':'新图开阔','new_handoff':'新图隔断传递','new_ring':'新图环形'}
def checked(tag):
    f=archive30(tag);stat=confirm(tag)
    with zipfile.ZipFile(f)as z:
        names=z.namelist()
        assert len(names)==len(set(names))<2000 and set(names)==set(stat['files'])and 'submission.py'in names
        assert f.stat().st_size<512*1024**2 and sum(r.file_size for r in z.infolist())<512*1024**2
        for r in z.infolist():
            assert r.filename.endswith(('.py','.npz'))and '/' not in r.filename
            data=z.read(r)
            assert inbytes(data)==stat['files'][r.filename]
            if r.filename.endswith('.py'):compile(data,r.filename,'exec')
    return stat
def comparison(tags):
    logs={};meta={tag:checked(tag)for tag in tags}
    ref=tags[0]
    for s in SUITES:
        linked=None
        for tag in tags[1:]:
            file=HOME/'logs'/f'{tag}-{s}-vs-{ref}.json'
            if not file.exists():
                from match30 import ready,score
                ready()
                score(tag,s,ref)
            q=read(file)
            assert q['conditions']==120 and q['suite']==s
            assert q['archive']==meta[tag]['archive'] and q['anchor']==meta[ref]['archive']
            if linked is None:linked=q['source']
            assert linked==q['source']
            for code,name,cost in [('new',tag,'new_cost'),('base',ref,'old_cost')]:
                data={r:q['blocks'][r][code]for r in GROUPS}
                v=(2*data['self']+3*data['cross']+2*data['transfer'])/7
                assert abs(v-data['overall'])<1e-8
                data['zero']=q['blocks']['overall']['zeros'][code=='new']
                data['n']=q['blocks']['overall']['n']
                data.update(q[cost]);logs[name,s]=data
    return meta,logs
def summary(tags):
    meta,info=comparison(tags);champ=tags[-1]
    avg=lambda t,a:float(np.mean([info[t,s][a]for s in SUITES]))
    name=lambda t:t.capitalize()
    lines=['# V30 同条件评测记录','',
        '四套本地测试各固定地图、队友、角色和随机种子，每套 120 个条件。综合采用 (2 × 已知图自协作 + 3 × 已知图陌生队友 + 2 × 新图迁移) / 7。各套综合分取等权平均。下表仅含本地实测。','',
        '用户回传的上一次正式 OJ 综合为 12.789，参考线为 13.038。尚未核对该次提交的 ZIP 摘要，无法用本地分差推算正式成绩。','',
        '## 四套实测','']
    def table(head,rows):
        lines.append('| '+' | '.join(head)+' |')
        lines.append('| :-- |'+' --: |'*(len(head)-1))
        for row in rows:lines.append('| '+' | '.join(map(str,row))+' |')
        lines.append('')
    top=['项目',*map(name,tags),*[f'{name(champ)} 相对 {name(i)}'for i in tags[1:-1]]]
    def item(label,f):
        return [label,*[f'{f(t):.4f}'for t in tags],*[f'{f(champ)-f(t):+.4f}'for t in tags[1:-1]]]
    table(top,[item(name(s),lambda t:info[t,s]['overall'])for s in SUITES]+[item('均分',lambda t:avg(t,'overall'))])
    lines+=['## 分项均分','']
    table(top,[item(v,lambda t:avg(t,k))for k,v in GROUPS.items()if k!='overall'])
    lines+=['## 稳定性与推理耗时','',
        '耗时均来自本机，单位为秒。平台负载和 CPU 型号会影响实测结果。','']
    grid=[]
    for t in tags:
        a=[info[t,s]for s in SUITES]
        line=[name(t),f"{sum(v['zero']for v in a)} / {sum(v['n']for v in a)}"]
        for k in ['init','batch','peak','total']:line.append(f'{max(v[k]for v in a):.3f}')
        grid.append(line)
    table(['版本','零单局','初始化峰值','单批峰值','单条件峰值','最长单套推理累计'],grid)
    lines+=['## 实测原包','']
    for tag in tags[1:]:
        item=meta[tag]
        lines+=[f"- [{name(tag)} 提交包](variants/{tag}/oj.zip)  总计 {item['size']:,} 字节，SHA256 为 "+chr(96)+item['archive']+chr(96)+'。']
    lines+=['','所有压缩包均已校验到每个归档文件。保留实测 ZIP 原件，由使用者自行上传 OJ。','']
    result=HOME/('对照-'+champ+'.md')
    result.write_text('\n'.join(lines),encoding='utf8')
    print(result.name,' '.join(f'{t}={avg(t,"overall"):.5f}'for t in tags))
if __name__=='__main__':summary(sys.argv[1:]or ['islet','cove','dory'])

