"""Write the version note directly from the paired measurements."""
from lab18 import *
def main():
    b=R/'logs';v=D/'validation'
    curr=read(b/'integration.json')
    signature=curr['archive']
    assert signature==freeze(R/'src') and curr['base']==freeze(R/'base')
    panels=read(b/'summary.json')
    first=read(D/'ablation/summary.json')
    comp=read(b/'contrast.json')
    assert comp['archive']==signature and all(m['archive']==signature for m in panels.values())
    further=read(v/'reserve.json')
    more=read(b/'reserve.json')
    rooms=read(b/'rooms.json')['all']
    guard=read(b/'guard.json')['counts']
    second=read(D/'ablation/second/contrast.json')
    ringloss=second['transfer']['maps']['ring']['gain']
    lastloss=read(D/'ablation/second/reserve.json')['ring']['gain']
    test=read(b/'verify.json')
    speed=read(b/'pinned-fresh.json')['summary']
    cold=read(b/'cold18.json')['rows']
    again=read(b/'recheck.json')['result']
    report=read(b/'taskscheck.json')
    assert sum(r['disagree'] for r in report.values())==0
    runs=[read(p)for p in (D/'train').glob('*.json') if not p.name.startswith('dry')]
    steps=int(sum(r['trace'][-1][1] for r in runs))
    def interval(nums):return f'{nums[0]:+.4f} 到 {nums[1]:+.4f}'
    rows=[]
    detail=[]
    for key,name in [('fresh','模仿学习'),('mix','混合搭档')]:
        g=panels[key]
        for item,u in [('综合',g['b']),('公开图自协作',g['public']['own']),('公开图陌生搭档',g['public']['cross']),('新图迁移',g['new']['combined']),('新图自协作',g['new']['own']),('新图陌生搭档',g['new']['cross'])]:
            rows.append(f"| {name} | {item} | {u['base']:.4f} | {u['v18']:.4f} | {u['delta']:+.4f} | {interval(u['ci'])} |")
        for sec,label in [('public','公开图'),('new','新图')]:
            x=g[sec]['families']['multiroom']['cross']
            detail.append(f"| {name} · {label} | {x['n']} | {x['base']:.4f} | {x['v18']:.4f} | {x['net']:+d} |")
    pg=comp['pg'];allpg=pg['all'];room=pg['maps']['9']
    joint=[]
    for j,ver in enumerate((17,18)):
        z=read(v/f'reserve-v{ver}.json')['rows']
        extra=np.array([[o['orders'] for o in m['rows']] for m in z if m['idx']==9])
        joint.append((int(extra.sum())+room['orders'][j],int((extra==0).sum())+room['zeros'][j],int(extra.size)+room['n']))
    assert joint[0][2]==joint[1][2]==528
    pg_count=joint[0][2]
    transfer=comp['transfer']
    compare=[]
    def record(name,x):
        a,c=x['orders']
        compare.append(f"| {name} | {x['n']} | {a} | {c} | {c-a:+d} | {(c-a)/x['n']:+.4f} | {x['zeros'][0]} → {x['zeros'][1]} |")
    record('强化学习搭档 · 七组',allpg)
    record('其中公开多房间图',room)
    record('其中长环图',pg['maps']['4'])
    record('新图 · 80 张',transfer['all'])
    for q,n in [('multiroom','多房间图'),('ring','环形图')]:
        record('其中新'+n,transfer['maps'][q])
    record('追加 · 四组强化学习搭档',dict(n=further['n'],orders=further['sums'],zeros=further['zeros']))
    record('追加 · 24 张新图',more['all'])
    record('追加新图中的多房间图',more['multiroom'])
    record('定稿后 · 16 张多房间图',rooms)
    shifts='、'.join(f"{pg['partners'][str(j)]['gain']:+d}" for j in range(7))
    rdelta='、'.join(f'{u:+d}' for u in further['by_trial'])
    big='、'.join(f'{u:+d}' for u in further['by_map'])
    warnings=sum(len(u['timing']['warnings'])for u in panels.values())
    sec=max(u['timing']['act_seconds']for u in panels.values())
    batch=max(u['timing']['max_batch_seconds']for u in panels.values())
    write=[]
    def add(txt):write.append(txt.strip())
    add(f"""
# 双人厨房 V18 修订版

[提交包](oj.zip) · [同步回放](replay.html) · [推理入口](src/submission.py) · [主测试明细](logs/summary.json) · [扩展测试](logs/contrast.json)

提交文件为本目录的 oj.zip，SHA-256 为 ［{signature}］。对照使用 V17 加速版，SHA-256 为 ［{curr['base']}］。13.038 是正式 OJ 的目标。本文只记录本地模拟和课程引擎的实测，没有代为提交。

## 主要结果

两套完整评测相对 V17 的变化分别为 {panels['fresh']['b']['delta']:+.4f} 和 {panels['mix']['b']['delta']:+.4f} 分。11 组强化学习搭档在公开多房间图上共 {pg_count} 局，交付从 {joint[0][0]} 增至 {joint[1][0]} 单，每局 {joint[0][0]/pg_count:.3f} → {joint[1][0]/pg_count:.3f} 单。零交付局数也从 {joint[0][1]} 增至 {joint[1][1]}。独立留出的 16 张多房间新图上，每局交付变化为 {rooms['mean']:+.4f} 单。局部改进和整套分数的变化幅度不同，不能据此推算正式 OJ 总分。

## 完整评测

两版各跑了两套。每套有 20 张图、120 个条件，每条件 16 局，每局 400 步。每次配对使用相同地图、初始状态、角色、搭档权重和随机数种子。先对同类地图求平均，再按图类等权计分。公开图自协作、公开图陌生搭档、新图迁移分别占 2/7、3/7、2/7。新图迁移的一半来自自协作，另一半来自陌生搭档。

| 队友构成 | 计分项 | V17 加速版 | V18 修订版 | 差值 | 配对差值 95% 区间 |
|---|---|---:|---:|---:|---:|
""")
    write[-1]+='\n'+'\n'.join(rows)
    add("""
模仿学习组在公开图使用 olive、clay、flint，在新图使用 clay、flint。混合组在公开图使用 balanced、patient、sienna，在新图使用 balanced、delivery。两套新图不同。区间按图内回合编号进行 4,000 次配对重采样，只反映固定地图与搭档下的回合波动。初版和修订版的设计用过这些结果，区间不包含选择策略带来的偏差。

### 单看多房间的陌生队友

| 分组 | 配对局数 | V17 每局 | V18 每局 | 净交付变化 |
|---|---:|---:|---:|---:|
""")
    write[-1]+='\n'+'\n'.join(detail)
    add("""
## 扩展与追加测试

强化学习搭档分别从不同随机种子训练。表中「其中」行属于上一总计。扩展测试不计入上面的综合分。七组搭档与 80 张新图都用于比较版本，第二轮增加四组搭档和 24 张新图。这四组搭档只测长环和公开多房间，追加新图各有 12 张环形图和多房间图。新图测试结果用于确定是否在环形图切换控制器。最终定稿后，又使用 16 张未参与选型的多房间图独立检查。

| 场景 | 配对局数 | V17 总单量 | V18 总单量 | 净交付变化 | 每局变化 | 零交付局数 |
|---|---:|---:|---:|---:|---:|---:|
""")
    write[-1]+='\n'+'\n'.join(compare)
    add(f"""
- 前七组强化学习搭档分别净变化 {shifts} 单。第一组含 7 张图，后六组各含 5 张图。两边角色的总变化为 {allpg['roles'][0]:+d} 和 {allpg['roles'][1]:+d} 单。即使平均交付数提高，部分搭档仍会出现堵门或重复拿放。
- 80 张扩展图按图类分层、以地图为单位重采样 20,000 次得到每局变化的 95% 区间 {interval(transfer['all']['map_ci'])}。两版均值相近，仍有地图出现退步。
- [追加四组](build/validation/reserve.json)分别变化 {rdelta} 单，按长环、公开多房间拆分为 {big} 单。[追加新图](logs/reserve.json)中，环形图变化 {more['ring']['gain']:+d} 单，多房间图变化 {more['multiroom']['gain']:+d} 单。

- 最后 [16 张多房间图](logs/rooms.json)上，每局交付变化为 {rooms['mean']:+.4f} 单。{rooms['wins']} 局增加，{rooms['losses']} 局减少，其余持平。

## 为什么改策略

1. **用工位分配控制一段连续动作。** 旧策略在长通道里有时会因为搭档转身而不断重选目标。新模型选择取洋葱、拿盘、投料、盛汤、交付、暂存、让行等 15 类动作。发生碰撞、库存改变或目标失效时可以提前结束任务。训练同时预测持物变化、碰撞和队友交互，在复训时增加对堵路及成品长时间无人端走的惩罚。共 {len(runs)} 个训练任务，主轨迹累计 {steps:,} 步。
2. **观察搭档再换岗。** 多房间图上先观察搭档与三种常见路线的偏差。观测不足 12 次时沿用原方案。早期偏差达到 58.5%，或至少 23 次观测后偏差达到 50%，才允许两个任务策略联合介入。任务经过合法性筛选，再按原动作偏好和近几步的重复情况重排。推理仅使用当前观测、固定策略参数和本局记录。
3. **新图上区分取料和取盘成本。** 如果两口锅分别靠近不同的物资点，跨房间搬运可能抵消换岗的好处，这种布局保留 V17 的分工。自协作时合并不同规划器找到的可用路径，对称处理两名厨师的位置，用剩余步数重新求出餐计划。候选路线须从当前状态完整模拟并多交单才能替换原路线。
4. **保留失败证据。** 初版在两套主测试中的变化是 {first['fresh']['b']['delta']:+.4f} 和 {first['mix']['b']['delta']:+.4f}。公开短环图上换岗的收益波动较大，修订版保留原策略。第二轮的新环形图上，扩展与追加测试分别变化 {ringloss:+d} 和 {lastloss:+d} 单。所以最终只在符合条件的新多房间图上启用新增的陌生搭档模型，保留新图的自协作路线重组。主动退到通道尽头的四种方式也未投入提交包。见[初版扩展结果](build/ablation/contrast.json)和[最终部署选择](logs/integration.json)。

## 提交检查

- 与上一轮相比，最终包中仅部署参数文件发生变化。逐局重测后核对了目标范围以外 {guard['protected']:,} 局的订单数，均与上一轮相同。[范围校验](logs/guard.json)还记录了目标范围内的变化局数。
- 对 {sum(r['n'] for r in report.values()):,} 组状态核对 C++ 训练端与 Python 端的特征、动作与转移，任务策略的贪心动作无差异。完整策略另做了[源码和解压包对照](logs/verify.json)，覆盖 {len(test['archive']['conditions'])*test['episodes']} 局，核对联合动作、订单、奖励、重置重放及单局与批量行为。
- 两套主测试的最慢条件为 {sec:.2f} 秒，最慢批次 {batch:.3f} 秒，出现 {warnings} 次阈值提示。单逻辑核重跑 {speed['episodes']} 局，最慢条件 {speed['max_wall']['condition']:.2f} 秒，最大批次 {speed['max_wall']['batch']:.3f} 秒，峰值工作集 {speed['peak_working_set_mib']:.1f} MiB，告警 {speed['alerts']} 条。另在单核重放最慢条件，订单与原记录一致，用时 {again['wall']['condition']:.2f} 秒。
- 20 张新图逐张在独立进程中测试前 21 步，最大单批耗时 {max(max(z['seconds'])for z in cold):.3f} 秒。正式评测单批上限 5 秒，单条件累计推理上限 120 秒。机器和负载会影响耗时。[单核记录](logs/pinned-fresh.json) · [冷启动](logs/cold18.json) · [独立复跑](logs/recheck.json)
""")
    add((D/'instructions18.md').read_text(encoding='utf8'))
    (R/'README.md').write_bytes(('\n\n'.join(write).replace('［',chr(96)).replace('］',chr(96))+'\n').encode())
if __name__=='__main__':main()

