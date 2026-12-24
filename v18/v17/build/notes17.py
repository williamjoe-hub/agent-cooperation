"""Generate an evaluation card from the actual two archives and the held-out tests."""
from lab17 import *
def fmt(d):
    lo,hi=d['ci']
    return f"{d['base']:.4f} | {d['v17']:.4f} | {d['delta']:+.4f} | {lo:+.4f} 到 {hi:+.4f}"
def main():
    sig=freeze(R/'src')
    sc=read(R/'logs/summary.json')
    alt=read(R/'logs/contrast.json')
    assert sig==alt['archive']
    rows=[]
    for suite,key in [('模仿学习','fresh'),('规则与模仿学习','mix')]:
        a=sc[key]
        assert a['archive']==sig
        for title,row in [('综合',a['b']),('公开图自协作',a['public']['own']),('公开图陌生协作',a['public']['cross']),
                          ('新图迁移',a['new']['combined']),('新图自协作',a['new']['own']),('新图陌生协作',a['new']['cross'])]:
            rows.append(f'| {suite} | {title} | {fmt(row)} |')
    def line(name,d):
        x,y=d.get('orders',d.get('sums'))
        u,v=d['zeros']
        return f"| {name} | {d['n']} | {x} → {y} | {y-x:+} | {(y-x)/d['n']:+.4f} | {u} → {v} |"
    pg,rep,out,blind=[read(D/'validation'/f'{s}.json')for s in ('summary','replications','external','blind')]
    h,k=[read(R/'logs'/f'{s}.json')['all']for s in ('hold','outside')]
    text='\n'.join(rows)
    timing=read(R/'logs/pinned-fresh.json')['summary']
    loaded=read(R/'logs/cold17.json')['rows']
    maxcold=max(max(x['seconds'])for x in loaded)
    n_checks=0
    for t in ['memorycheck','shelfcheck']:
        vals=read(R/'logs'/f'{t}.json').values()
        assert sum(v['disagree'] for v in vals)==0
        n_checks+=sum(v['n'] for v in vals)
    runs=[read(p)['trace'][-1] for p in (D/'train').glob('*.json') if not p.stem.startswith('dry')]
    steps,branch,comp=[int(sum(r[j] for r in runs if len(r)>j)) for j in (1,5,6)]
    assert len(runs)==25 and steps==497920000
    warnings=sum(len(s['timing']['warnings']) for s in sc.values())
    least=min((r['mean'],r['map'],r['partner'],r['role'])for r in read(R/'logs/src-fresh.json')['rows']if r['role']!=-1)
    transfer=alt['transfer']['all']
    lo,hi=transfer['map_ci']
    families={'open':'开放','ring':'环形','bottleneck':'瓶颈','handoff':'隔断传递','multiroom':'多房间'}
    family='\n'.join(line(n,alt['transfer']['maps'][f])for f,n in families.items())
    maps='\n'.join(line(public()[int(i)]['id'],v)for i,v in alt['pg']['maps'].items())
    peer='\n'.join(f"| {x} | {s['public']['partner'][x]['delta']:+.4f} | " + (f"{s['new']['partner'][x]['delta']:+.4f}" if x in s['new']['partner'] else '未测试')+' |' for s in sc.values()for x in s['public']['partner'])
    detail=[]
    for label,s in zip(('模仿学习','规则与模仿学习'),sc.values()):
        for part,key in [('公开图','public'),('新图','new')]:
            for name,stats in s[key]['partner'].items():
                for role,t in stats['roles'].items():
                    detail.append(f"| {label} | {part} | {name} | {role} | {t['base']:.4f} | {t['v17']:.4f} | {t['delta']:+.4f} |")
    matrix='\n'.join(detail)
    q={name:s['b'] for name,s in sc.items()}
    info=read(R/'logs/integration.json')
    checks=read(R/'logs/verify.json')
    assert sig==checks['archive_sha256']==info['archive']
    stress=read(D/'ablation/cold-parallel.json')['rows']
    busy=read(D/'ablation/cold-busy.json')['rows']
    bmax=max(max(r['seconds'])for r in busy)
    cmax=max(max(r['cpu'])for r in busy)
    rec=read(R/'logs/recheck.json')
    assert rec['archive']==sig and rec['result']['orders_verified']
    again=rec['result']
    slow=[r for r in stress if max(r['seconds'])>5]
    stress_max=max(max(r['seconds']) for r in stress)
    cpu_peak=max(max(r['cpu']) for r in stress)
    assert sig==read(R/'logs/pinned-fresh.json')['archive_sha256']==read(R/'logs/cold17.json')['archive']
    alarms=[(r['map'],r['partner'],r['role'],r['alerts'])for r in read(R/'logs/pinned-fresh.json')['rows'] if r['alerts']]
    risk='，'.join(f"{m} 与 {n} 角色 {j}，涉及 {', '.join(al)}"for m,n,j,al in alarms)
    risk=('触发提示的条件包括 '+risk+'。') if alarms else ''
    speed=read(R/'logs/speed.json')
    fast=freeze(R/'fast/src')
    assert fast==speed['archive']==read(R/'fast/logs/verify.json')['archive_sha256']
    new_check=read(R/'fast/logs/verify.json')
    assert {n for n,h in checks['files_sha256'].items() if h!=new_check['files_sha256'][n]}=={'cross.py','robust.py','dynamics.py'}
    for a,b in zip(checks['archive']['conditions'],new_check['archive']['conditions'],strict=True):
        assert all(a[k]==b[k]for k in ('orders','joint_actions_sha256','map','role'))
    quick=read(R/'logs/rapid.json')['result']
    fcold=read(R/'logs/fastcold.json')['rows']
    fpeak=max(max(r['seconds'])for r in fcold)
    fcount=sum(max(r['seconds'])>5 for r in fcold)
    equal=[read(R/'logs'/f'equal-{n}.json')for n in ('fresh','mix')]
    assert all(v['archive']==fast and v['baseline']==sig for v in equal)
    max_batch=max(r['maximum']['max_batch_seconds']for r in equal)
    max_time=max(r['maximum']['act_seconds']for r in equal)
    body=f"""# 双人厨房 V17

[同步回放](replay.html) · [完整对照](logs/summary.json) · [额外样本](logs/contrast.json) · [推理入口](src/submission.py)

## 提交与版本

建议上传 [fast/oj.zip](fast/oj.zip)，SHA-256 为 `{fast}`。解压复现包后，先运行 `build/rebuild17.py`，再运行 `build/speed17.py` 生成它。根目录 `oj.zip` 保留为缓存优化前的对照版，SHA-256 为 `{sig}`。比较基线是 V16，SHA-256 为 `{alt['baseline']}`。没有代为提交到 OJ。13.038 是正式评测目标，以下结果不能用于确认达标。

## 主要发现

和 V16 同条件对比，模仿学习组综合分变化 {q['fresh']['delta']:+.4f}，混合队友组变化 {q['mix']['delta']:+.4f}。额外 80 张新图配合均值提高 {transfer['delta']:.4f} 单，留出强化学习搭档均值提高 {alt['blind']['all']['delta']:.4f} 单。局部改善未转化成稳定的大幅提分。两套测试都保留了原有的自协作成绩。

## 提交版的耗时核验

在确定策略后，对相同路线、工位候选和计时器状态使用有容量上限的缓存。搜索顺序和权重都没有改变。只有 `cross.py`、`robust.py` 和 `dynamics.py` 有改动。192 局独立校验中，每局的联合动作摘要与交付数都一致。加速包重新完成 [全模仿测试](logs/equal-fresh.json) 和 [混合测试](logs/equal-mix.json)，3,840 局订单数与策略定稿时逐局相同。额外压力测试与示例回放基于缓存优化前的同一策略。

- 单独复测原来最慢的新多房间条件，使用相同逻辑核、搭档和起点。实际耗时从 {again['wall']['condition']:.2f} 降至 {quick['wall']['condition']:.2f} 秒，进程 CPU 时间从 {again['cpu']['condition']:.2f} 降至 {quick['cpu']['condition']:.2f} 秒。峰值工作集 {quick['peak_working_set_mib']:.1f} MiB。详见 [加速复测](logs/rapid.json)。
- 两套评测中最慢条件 {max_time:.2f} 秒，最慢单次批量调用 {max_batch:.2f} 秒。另在 20 张新图上启动独立进程检查开局，最大批次 {fpeak:.2f} 秒，超过 5 秒的地图有 {fcount} 张。详见 [冷启动](logs/fastcold.json) 和 [压缩包与源码校验](fast/logs/verify.json)。
- 单个 CPU 份额下，课程要求每批不超过 5 秒，单条件累计推理不超过 120 秒。机器负载会影响实际耗时，无法保证在正式平台上没有超时。

## 本地整套复测

同一套测试内两版使用相同地图、出生配置、队友权重和随机种子。每版每套 20 张图、120 个条件，每条件 16 局，每局 400 步。综合分按地图类别等权、组内地图等权及自协作 2/7、公开图陌生队友 3/7、新图迁移 2/7 计算。新图迁移含各一半自协作和陌生队友协作。

| 队友构成 | 项目 | V16 | V17 | 差值 | 差值的 95% 区间 |
|---|---|---:|---:|---:|---:|
{text}

区间按图内配对的回合编号重采样 4,000 次，反映固定地图和队友下的回合波动。公开图和新图的样本有限，跨队友、跨地图的变动可能更大。两套样本中的零交付局数分别为 {q['fresh']['zeros'][0]} → {q['fresh']['zeros'][1]} 和 {q['mix']['zeros'][0]} → {q['mix']['zeros'][1]}。模仿学习组的最低配合条件是 {least[1]} 与 {least[2]}，我方角色 {least[3]}，均值 {least[0]:.4f}。详见 [逐局订单及种子](logs/src-fresh.json)。

| 搭档 | 公开图每局变化 | 新图每局变化 |
|---|---:|---:|
{peer}
| delivery | 未测试 | {sc['mix']['new']['partner']['delivery']['delta']:+.4f} |

<details>
<summary>各搭档与两个角色的分项成绩</summary>

| 组别 | 地图 | 搭档 | 我方角色 | V16 | V17 | 差值 |
|---|---|---|---:|---:|---:|---:|
{matrix}

</details>

## 学习型搭档压力测试

在公开图上使用由示范初始化后再做策略梯度更新的搭档。首组 7 张图，后续每组 5 张图。每张图、每个角色各 24 局。发现首组卡死后修改过接手策略，所以前五组用作开发复测。第六、第七组另用新权重和新种子，等候选策略确定后才用于比较。它们包含开放图，不包含第 6 号环形图，各批的单数不可直接横比。

| 组别 | 配对局数 | V16 → V17 订单 | 净增 | 每局变化 | 零单局数 |
|---|---:|---:|---:|---:|---:|
{line('首组',pg)}
{line('第 2、3 组',rep)}
{line('第 4、5 组',out)}
{line('第 6、7 组，留出',blind)}
{line('七组合计',alt['pg']['all'])}

| 公开图 | 配对局数 | V16 → V17 订单 | 净增 | 每局变化 | 零单局数 |
|---|---:|---:|---:|---:|---:|
{maps}

在全部 1,776 局中，V17 多交付的有 341 局，少交付的有 346 局，另有 1,089 局持平。净收益来自部分对局改善幅度更大。公开多房间图减少 53 单。单看第六、第七组，角色 0 减少 3 单，角色 1 增加 41 单。因而无法据此断言能稳定适应正式 OJ 的未知搭档。

## 换地图后的配合

以下 80 张地图只测陌生搭档配合，每图两种角色、每个角色 6 局。首批使用 8 个搭档，第二批使用 luna、coral、pine。这些是额外的配对测试，不能当作上表含自协作的迁移分。按地图类别分层、以整张地图为单位重采样 20,000 次，平均变化的 95% 区间为 {lo:+.4f} 到 {hi:+.4f}。在 80 张图中，{transfer['better']} 张总订单提高，{transfer['worse']} 张减少，其他持平。

| 测试 | 配对局数 | V16 → V17 订单 | 净增 | 每局变化 | 零单局数 |
|---|---:|---:|---:|---:|---:|
{line('首批 40 图',h)}
{line('第二批 40 图',k)}
{line('合计',transfer)}
{family}

多房间新图合计多交付 71 单，公开多房间图和新图采用的搭档及布局不同。两批新图都只用于额外对照，未与主测试平均。主测试发现的隔断传递失败参与了修订，不能当成独立盲测。

## 策略和失败案例

- 同步执行时沿用 V16 双人计划。观测偏离预测后，V17 依据本局队友移动、持物变化、与常见工作路线的偏差、等待和碰撞记录选择分支。推理只用可见观测和本局历史判断搭档行为。配置和权重摘要见 [集成记录](logs/integration.json)。
- 在不确定的动作上，训练时从同一状态出发，固定搭档和随机流，各试一个动作并继续模拟最多 15 步，再用价值函数补足后续回报。将两条路径的差异作为 PPO 以外的训练信号，辅助预测队友动作、持物变化与阻塞。共 25 个训练任务，主轨迹 {steps:,} 步，另比较 {comp:,} 对动作，分支模拟 {branch:,} 步。数值来自各任务最后一行的累计计数。
- 新图按可达区域选择策略。环形、瓶颈和多房间图结合早期与后期模型，保留原动作偏好。隔断图从可到达的传递台、取物点、锅和交付点中选择工作。开放新图沿用 V16。隔断持续堵塞时，供料方撤下多余洋葱，调整盘子占位。原来失败的三局用同一引擎初始化后，分别由 0 单变为 1、4、4 单，属于已知案例回归检查。最终模仿组在另一侧角色仍出现 1 局零交付，隔断图配合均值比 V16 低 0.1484 单。经验状态图未带来稳定收益，未加入推理。
- 长环厨房里，搭档曾拿盘守在空锅前，我方持洋葱在过道往返。新策略在长时间不换手、灶台停滞时，重新搜索不穿过搭档位置的工位，必要时先放下手里的食材。开发复测见 [240 局](build/bigloop.json)。首组回放中，同一起点由 1 单变为 7 单。
- 短环厨房两口锅共用入口。第 1 组我方角色 1 的第 16 局由 4 单降到 0 单。两锅已熟，搭档手持洋葱停在唯一入口，我方拿盘换位也没能装汤。回放中保留这个失败样本。全图套用接管策略存在抢活风险，只在选定地图启用。回放选取的正负样本均不能代表总体均值。

## 训练划分和缓存优化前的核验

- 动作模型的生成图训练种子为 6518620–6518811，隔断训练为 7639620–7639779。动作与递送模型使用 team、coop、clerk、moss、rose、birch、lilac、weave 等示范策略，部分配置混合规则和历史学习型队友。训练入口和具体组合见 [fit17](build/fit17.py) 与 [conveyor17](build/conveyor17.py)。
- 评估用的三个模仿搭档另用 8117321、8117322 生成示范。主测试两套新图分别用 8926171–8926172 和 8926271–8926272。另加两批新图为 9123871–9123878 和 9127891–9127898。旧版与新版同条件重跑。主测试曾用于定位问题，见 [初版记录](build/ablation/summary.json)。
- C++ 与 Python 校验 {n_checks:,} 个动作，未发现动作差异。压缩包与源码通过 {checks['episodes']*len(checks['archive']['conditions'])} 局对照，涵盖动作、奖励、顺序重置与单局和批量一致性。两套整图测试共出现 {warnings} 个超时阈值提示。另用单个 Windows 逻辑核隔离复跑 {timing['episodes']} 局，告警 {timing['alerts']} 个，最慢条件 {timing['max_wall']['condition']:.2f} 秒，最大批次 {timing['max_wall']['batch']:.3f} 秒。20 张新图的冷启动检查最大批次为 {maxcold:.3f} 秒。首次冷启动检查与多组评估同时运行时，{len(slow)} 张图单次耗时超过 5 秒，最高 {stress_max:.2f} 秒，该轮的最大进程 CPU 时间为 {cpu_peak:.2f} 秒。保留 [高负载记录](build/ablation/cold-parallel.json) 便于复核。另一次[冷启动复测](build/ablation/cold-busy.json)最高耗时 {bmax:.2f} 秒，进程 CPU 时间最高 {cmax:.2f} 秒。见 [单核记录](logs/pinned-fresh.json) 和 [冷启动记录](logs/cold17.json)。
- {risk}在另一个逻辑核心上[单独重跑最慢条件](logs/recheck.json)，地图 {again['map']}，搭档 {again['partner']}，角色 {again['role']}。实际耗时 {again['wall']['condition']:.2f} 秒，进程 CPU 时间 {again['cpu']['condition']:.2f} 秒，最大批次 {again['wall']['batch']:.2f} 秒，16 局订单与原记录一致。实际等待时间会受同机负载影响。单批次上限 5 秒、整条件上限 120 秒。高负载下存在超时风险，正式 OJ 运行时间需由平台确认。

"""
    (R/'README.md').write_bytes((body+(D/'instructions17.md').read_text(encoding='utf8')).encode())
if __name__=='__main__':main()
