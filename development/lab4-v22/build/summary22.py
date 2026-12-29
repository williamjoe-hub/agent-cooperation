"""Export human-readable local scores and a self-contained replay."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parents[1]
F=R/'release'
def read(p):return json.loads(p.read_bytes())
def load(name):return read(F/'logs'/f'{name}.json')
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
summary=load('summary')
first=read(R/'logs/summary.json')
audit=load('audit')
pack=load('integration')
assert audit['archive']==pack['archive']==h(F/'oj.zip')
names={'fresh':'独立模仿学习组','mix':'混合队友组'}
metrics=[('综合','b',None),('公开图自协作','public','own'),('公开图陌生队友','public','cross'),('新图综合','new','combined'),('新图自协作','new','own'),('新图陌生队友','new','cross')]
cols=['测试组','赛道','V19','V22','V22-S','相对 V19','配对差值 95% 区间']
table=['| '+' | '.join(cols)+' |','|---|---|---:|---:|---:|---:|---:|']
html='<div class="panel"><h2>本地对照 &nbsp;·&nbsp; 每组 1,920 局</h2><div class="r"><table><thead><tr>'+''.join('<th>'+col+'</th>'for col in cols)+'</tr></thead><tbody>'
for k,label in names.items():
    old,new=first[k],summary[k]
    for name,key,sub in metrics:
        a,b=(s[key] if sub is None else s[key][sub]for s in (old,new))
        assert a['base']==b['base']
        lo,hi=b['ci']
        row=[label if not sub else '',name,f"{b['base']:.3f}",f"{a['v22']:.3f}",f"{b['v22']:.3f}",f"{b['delta']:+.3f}",f"[{lo:+.3f}, {hi:+.3f}]"]
        table.append('| '+' | '.join(row)+' |')
        html+=('<tr class="total">'if not sub else '<tr>')+''.join('<td>'+s+'</td>'for s in row)+'</tr>'
html+='</tbody></table></div><p>两组的队友和新增地图不同。V22-S 重新评测了单锅图，其余结果来自同一执行路径的 V22-R。区间来自固定地图和搭档下的回合重采样，不代表正式 OJ。综合分按自协作、陌生队友、新图迁移分别占 2/7、3/7、2/7 计算。</p></div>'
page=(R/'index.html').read_text(encoding='utf8')
page=page.split('<div id="performance">')[0]+'<div id="performance">'+html+'</div>\n<footer>'+page.split('<footer>')[-1]
(R/'index.html').write_bytes(page.encode())
for name in ('data.js','viewer.js'):
    page=page.replace(f'<script src="{name}"></script>','<script>'+(R/name).read_text(encoding='utf8')+'</script>')
(R/'replay.html').write_bytes(page.encode())
rec=read(R/'logs/replay.json')
rec['digest']=h(R/'replay.html')
(R/'logs/replay.json').write_bytes(json.dumps(rec,indent=1).encode())
lines=['# 双人厨房 V22-S','','正式提交使用 [release/oj.zip](release/oj.zip)。[同步回放](replay.html) 可以在本地直接打开。根目录 oj.zip 是初版 V22，revised/oj.zip 是含单锅实验的 V22-R。两者均保留用于复核。','',
       '比较对象为 V19。所有测试均在本机运行，未知的 OJ 布局、冻结队友和随机种子都没有用于训练或测试。不能把本地差值加到以往榜单分数上预测下一次成绩。','',
       '## 成绩','',*table,'','每套测试各有 10 张公开图和 10 张生成图。每个条件 16 局、每局 400 步，共 120 个条件。先按角色、队友、地图和地形逐层平均，自协作、陌生队友、新图综合分别占 2/7、3/7、2/7。新图自协作与陌生队友各占一半。区间由 4,000 次配对重采样得到，只描述固定地图和搭档下的局内波动。','',
       '第一组的公开搭档为独立拟合的 delta、kiwi、bronze，每个训练集含 160,000 条样本，生成图使用后两者。第二组的公开搭档为 balanced、patient、glow，生成图为 balanced、delivery。glow 曾用于开发。初版结果用于决定短环和开放图的修订，复测中重复使用的样本归入回归测试。','',
       '| 测试 | 版本 | 交付总数 | 每局差值 | 胜 / 平 / 负 | 零交付 |','|---|---|---:|---:|---:|---:|']
def add(label,v,z):
    counts=z.get('counts',z.get('orders'));n=z['n'];w=z['wins'];l=z['losses']
    lines.append(f"| {label}（{n} 局） | {v} | {counts[0]} → {counts[1]} | {(counts[1]-counts[0])/n:+.3f} | {w} / {n-w-l} / {l} | {z['zeros'][0]} → {z['zeros'][1]} |")
for k,t in (('pg','强化学习队友复测'),('unseen-pg','新训练种子的强化学习队友'),('rooms','额外多房间图'),('hold','额外 40 图 A'),('outside','额外 40 图 B')):
    add(t,'V22-S' if k.endswith('pg')else'V22',audit['checks'][k])
for k,label in names.items():
    add(label,'V22-S',dict(summary[k]['b'],counts=[sum(sum(r['orders'])for r in read(R/'logs'/f'{p}-{k}.json')['rows'])for p in ('base','release')]))
lines+=['','表中的总数直接加总，未按赛道加权。额外新图压力测试使用 V22。初版与 V22-R 都从压缩包跑满了每组 1,920 局。最终版撤回单锅实验，每组由新包直接重跑单锅图的 112 局，其余 1,808 局沿用 V22-R 中同一路径的结果。通过逐文件比对和棋盘匹配确认，差异只涉及单锅分支。两组强化学习测试均从最终策略重跑。复测中的 816 局使用 17 组冻结策略，额外挑战对三张改动图分别新训练两个伙伴，共 192 局。','',
        '## 风险与取舍','']
for k,label in names.items():
    s=summary[k]
    sub=[(d['cross']['delta'],n)for sec in ('public','new')for n,d in s[sec]['maps'].items()]
    lo,hi=min(sub),max(sub)
    lines.append(f"- {label}的陌生队友分项，最大增益为 {hi[1]}（{hi[0]:+.3f}），最低为 {lo[1]}（{lo[0]:+.3f}）。")
for k,label in [('pg','复测'),('unseen-pg','新种子')]:
    vals=load(k)['summary']
    lines+=['- 强化学习搭档'+label+'中各图相对 V19 的净交付数为 '+'、'.join(public_name+f" {vals[str(idx)]['net']:+d}" for idx,public_name in enumerate([s['id']for s in read(R/'public-maps.json')]) if str(idx)in vals)+'。']
lines+=['','选择 V22-S 的依据是强化学习队友的稳健性。初版在两套主测略高，但在 816 局强化学习搭档复测中少交付 42 单。修订后同批多交付 3 单。另用 192 局新种子对照，单锅实验版少交付 51 单，最终版多交付 6 单。这批新种子参与了撤回决策。','',
    '独立模仿学习组的多房间新图 multiroom-9215792 中，与 bronze 配合时角色 1 有一局从 2 单降到 0 单。其他地图和搭档上的改善不能消除这项风险。两组额外 40 张新图的跨队友收益也未稳定为正。','',
    '另有一次 20 张生成图、320 局自协作的模块对照，完整跑到第 400 步，交付总数由 4196 升到 4241。多房间和瓶颈图各增加 19 单。该组只反映自协作，具体数据见 pair/results22.json。','',
    '## 策略变更','',
    '1. 继承 V19 通过环境交互训练的策略网络和选项模型，保留状态回退。重做后段决策时，先用开发搭档做轨迹搜索和随机策略迭代，再按实际剩余步数向前回推最后 94 步的交付价值。只保存可到达状态中的动作例外。推理使用固定权重和本局观察。','2. 按队友的实际动作和进度更新多种行为模型的可信度。短环和已知开放图分别观察至少 36 步、48 步再介入。单锅小图的实验动作表在新种子上少交付 57 单，已完全撤回。强制按强化学习搭档的平均行为规划导致退步，已移除此分支。','3. 短传图按供料角色训练交接表。其他分区不套用该表。新图自协作对候选接力路线逐条模拟到终局，只接受能提高交付量的替代方案。陌生队友分项遇到重复拿盘或锅与手持物不匹配时，短暂调整工作目标。','4. 只有静态地形、不可变权重和按输入状态计算的纯函数结果可以复用。每个回合单独追踪动作、等待时间和分工，重置后清除。训练脚本、测评搭档及逐局数据均在 OJ 压缩包外。','',
    '## 核验','',f"- 推荐包包含 {pack['files']} 个文件，压缩 {pack['compressed']/2**20:.2f} MiB，展开 {pack['expanded']/2**20:.2f} MiB。SHA-256 为 `{pack['archive']}`。",'- 初版、实验版和最终版均通过源码和解压副本的动作、订单、回合重置和批量与单局一致性检查。']
for k,label in names.items():
    t=summary[k]['timing']
    lines.append(f"- {label}的对照记录中，最慢初始化 {t['init_seconds']:.3f} 秒，最慢单批 {t['max_batch_seconds']:.3f} 秒，单条件策略调用累计最高 {t['act_seconds']:.3f} 秒，耗时告警 {len(t['warnings'])} 项。")
if (F/'logs/pinned-fresh.json').exists():
    q=load('pinned-fresh')['summary']
    lines.append(f"- 另对高耗时条件进行单核隔离重放，复核 {q['episodes']} 局，内存峰值 {q['peak_working_set_mib']:.1f} MiB，告警 {q['alerts']} 项。详细限制与时延见 release/logs/pinned-fresh.json。")
lines+=['','## 复现','',
    '使用与项目匹配的 Python 和依赖，见 environment.yml 及 requirements 文件。若使用 reproduction.zip，请先解压至较短的路径。以下命令在解压根目录依次执行。第一个命令从已保存的学习结果重新生成三个提交包，并核对哈希。','',
    '```powershell','python -E -B build/rebuild22.py','python -E -B release/src/verify.py','python -E -B build/check22.py','python -E -B build/scores22.py --release','```','',
    '完整训练与验证的命令见 [build/EXPERIMENTS.md](build/EXPERIMENTS.md)。本地展示页面按订单差值选择进步和退步样本，逐局核对订单数，选入的对局不具有随机代表性。','',
    '代码和实验整理使用了 OpenAI Codex，包含算法设计、实现、运行测试与结果汇总。保留课程提供的模拟器、许可和历史训练依赖。正式提交时应按课程要求如实说明 AI 协助和训练结果。']
(R/'README.md').write_bytes(('\n'.join(lines)+'\n').encode())
print('summary ready',rec['digest'])
