"""Write the measurement record using only the final archived trajectories."""
from lab19 import *
def main():
    L=R/'logs'
    V=D/'validation'
    sig=freeze(R/'src')
    q=read(L/'summary.json')
    c=read(L/'contrast.json')
    locked=read(V/'locked.json')
    speed=read(L/'pinned-fresh.json')
    maxspeed=read(L/'recheck.json')
    cold=read(L/'cold19.json')
    check=read(L/'verify.json')
    rooms=read(L/'rooms.json')['all']
    extra=read(L/'lastrooms.json')['all']
    outside=read(L/'newrooms.json')['all']
    assert sig==read(L/'newrooms-src.json')['archive']
    assert sig==c['archive']==speed['archive_sha256']==maxspeed['archive']==cold['archive']==check['archive_sha256']
    assert sig==read(V/'locked-v19.json')['archive']==read(L/'lastrooms-src.json')['archive']
    assert sig==read(L/'integration.json')['archive']==read(L/'rooms-src.json')['archive']
    assert all(d['archive']==sig for d in q.values())
    crosscheck=read(L/'taskscheck.json')
    assert all(x['disagree']==0 for x in crosscheck.values())
    stress=max(max(r['seconds'])for r in read(L/'stress-timing.json')['rows'])
    lines=['# V19 双人厨房协作实验','',
        '提交文件为 oj.zip。以下数字来自本地对照，正式 OJ 仍需另行提交。训练和测试不使用隐藏地图、隐藏队友或跨回合记忆。','',
        '最终提交包 SHA-256 为 '+sig+'。','',
        '## 本地综合指标','',
        '每组 120 个条件，每个条件 16 局，每局 400 步。同地图、同角色和同一随机流配对。按课程规定先在地图内平均，再按五类地图平均。自协作、陌生队友和新图分别占 2/7、3/7、2/7。','',
        '|搭档组合|V18|V19|差值|95% 配对区间|已知图自协作变化|已知图交叉变化|新图变化|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,title in [('fresh','三名模仿学习队友'),('mix','规则和模仿学习混合')]:
        h=q[name];b=h['b'];p=h['public']
        lines.append(f"|{title}|{b['base']:.4f}|{b['v19']:.4f}|{b['delta']:+.4f}|{b['ci'][0]:+.4f} 至 {b['ci'][1]:+.4f}|{p['own']['delta']:+.4f}|{p['cross']['delta']:+.4f}|{h['new']['combined']['delta']:+.4f}|")
    lines+=['','第一组已知图搭档是 tide、mint、glow，新图使用后两者。第二组已知图使用 balanced、patient、sienna，新图使用 balanced、delivery。区间按地图内配对局重采样 4,000 次。版本选择用到了这两组数据，区间未覆盖隐藏搭档、地图选择与反复选型的影响。','',
        '## 扩展检查','',
        '|测试集|配对局数|V18 总单数|V19 总单数|净变化|每局变化|零单局 V18 → V19|',
        '|---|---:|---:|---:|---:|---:|---:|']
    def row(title,m):
        a,b=m.get('orders',m.get('sums'))
        lines.append(f"|{title}|{m['n']}|{a}|{b}|{b-a:+d}|{(b-a)/m['n']:+.4f}|{m['zeros'][0]} → {m['zeros'][1]}|")
    row('参与选型的策略梯度搭档',c['pg']['all'])
    row('其中的公开多房间图',c['pg']['maps']['9'])
    row('收紧已知图策略后追加的四组策略梯度搭档',locked)
    row('80 张扩展新图',c['transfer']['all'])
    row('其中的 16 张多房间图',c['transfer']['maps']['multiroom'])
    row('另 16 张参与选型的多房间图',rooms)
    row('另 24 张参与复核的多房间图',extra)
    row('最终冻结后另 16 张多房间图',outside)
    lines+=['','表中“其中”两项来自上一行。扩展检查使用本地状态转移模拟器，不加入综合分。最后四组搭档分别与双方策略配对，按短环、开阔、已知环形、瓶颈、多房间排序，净变化依次为 '+ '、'.join(f'{v:+d}' for v in locked['by_map'])+' 单。这四组是在已知图策略调整后产生的，后续只修改未见地图上的位置编码和接管。各地图和训练种子的差异见 [统计文件](build/validation/locked.json)。','',
        '## 控制器与取舍','',
        '1. 从 V18 真实访问的状态出发，按本地队友动作分布展开稀疏状态图。用折扣动态规划评估动作，给过早离开状态图和不必要的台面放置增加代价。只保留运行时所需的有序状态键和动作。','2. 通过当局可见的停顿、掉头、重复动作和物品变化计算行为特征。在长时间没有进展时才放宽短环和公开多房间的干预条件。分数来自回合内特征，不能直接确定队友身份。','3. 以 V18 权重初始化时长可变的 PPO 工作台策略。400 维输入保留前 208 维并加入两名玩家的位置、四向移动代价和队友接近目标的方向。公开多房间使用 guard9，陌生开阔和多房间使用 hall 系列。每个 guard 模型训练 2,432 万环境步，每个 hall 模型训练 2,048 万步。','4. 当新多房间图中取料与取盘的路线指向不同的锅，或两条路线都很短，保留 V18 的分工。其他新多房间图也须在当局连续 135 步没有观测到交付并达到动作偏差阈值后才允许切换。陌生环形和瓶颈图自协作会合并多个搜索器产生的可行转移。候选路线经完整模拟能多送单时才替换。','5. 初版在一组已知环形图上出现明显下降，撤回长环改动并补充了已知环形图的队友判别。第二版在四组追加搭档的 960 局中比 V18 少 93 单，所以末版收紧短环和多房间的切换条件，撤回已知开阔图改动。两轮记录分别保存在 build/ablation 和其下的 second 目录。随后修复位置编码问题。追加的 24 张多房间图曾出现正常出餐被打断的现象，最终限制了接管时机。24 张图的结果属于回归测试。最终冻结后另测的 16 张新图没有用于选型。','',
        '## 运行与校验','',
        f"修正了大图中格子编号超出位置编码范围的处理。C++ 训练端与 Python 推理端对照 {sum(x['n'] for x in crosscheck.values()):,} 个单步状态，三个网络的贪心动作均一致。见 [核验数据](logs/taskscheck.json)。修正前的重负载并行检查中单批最长 {stress:.3f} 秒，超出 5 秒上限，详见 [当时的计时记录](logs/stress-timing.json)。该次测试和最终复测的负载不同，无法把耗时差异归因于编码修改。",
        '',
        f"源码和解压包通过一致性测试。Windows 单逻辑核隔离回放 {speed['summary']['episodes']} 局，最长一批 {speed['summary']['max_wall']['batch']:.3f} 秒，最长条件 {speed['summary']['max_wall']['condition']:.2f} 秒，峰值工作集 {speed['summary']['peak_working_set_mib']:.1f} MiB，告警 {speed['summary']['alerts']} 条。20 张新图冷启动最长一批 {max(max(r['seconds']) for r in cold['rows']):.3f} 秒。不同硬件与正式运行环境的耗时可能不同。",
        '', '可打开 [双版本回放](replay.html) 查看有提升、持平和下降的个例，这些例子按结果挑选。完整分项见 [评测数据](logs/summary.json) 和 [扩展统计](logs/contrast.json)。','']
    mapping={'coord_ring':'短环','counter_circuit':'长环','known-ring':'已知环形','known-bottleneck':'瓶颈','known-multiroom':'多房间'}
    part=['### 已知图与模仿学习队友的配合','','|地图|V18 每局|V19 每局|每局变化|','|---|---:|---:|---:|']
    for key,title in mapping.items():
        m=q['fresh']['public']['maps'][key]['cross']
        part.append(f"|{title}|{m['base']:.4f}|{m['v19']:.4f}|{m['delta']:+.4f}|")
    part+=['','其余五张公开图在本组结果中交付数不变。策略梯度搭档的结果波动较大，不能把模仿学习队友上的提升直接外推到所有隐藏队友。','']
    i=lines.index('## 扩展检查')
    lines[i:i]=part
    doc=(D/'reproduce.md').read_text(encoding='utf-8-sig')
    (R/'README.md').write_bytes(('\n'.join(lines)+'\n'+doc).encode())
if __name__=='__main__':main()





