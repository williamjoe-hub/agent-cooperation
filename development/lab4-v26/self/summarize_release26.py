"""Generate an internal handoff from replay evidence. No part of this file ships."""
from setup26 import *
def read(name):return json.loads((WORK/(name+'.json')).read_text())
def fmt(label,group):
 return f"| {label} | {group['maps']} | {group['episodes']} | {group['prev']:.6f} | {group['new']:.6f} | {group['gain']:+.6f} | {group['wins']} | {group['losses']} |"
def pressure(label,r):
 g=r['all']
 return f"| {label} | {g['dual_cpu'][0]:.2f} | {g['dual_cpu'][1]:.2f} | {g['dual_peak'][1]:.3f} | {g['peak_private']} |"
def main():
 audit=read('release26b-manifest')
 fresh=read('fresh26-paired')
 stress=read('hotfinal-paired')
 extra=read('multifinal-paired')
 assert fresh['all']['maps']==100 and stress['all']['maps']==5 and extra['all']['maps']==20
 labels={'multiroom':'多房间','bottleneck':'瓶颈','open':'开阔','ring':'环形','handoff':'隔断','all':'合计'}
 lo,hi=fresh['timings']['map_stratified_CI95']
 pub=read('publishable-public')
 p3,p5=pub['3'],pub['5']
 sections=[
 '# V26B 自协作验证记录',
 '## 冻结文件与接入',
 '将 `release26b` 中的 7 个文件覆盖或添加到 V25 Harbor 根目录。在 `submission.py` 中把 `from slope25 import Team` 改为 `from selfanchor26 import Team`。保留 `import slope25` 及原有的生命周期管理调用。',
 '基线压缩包的 SHA256 为 `'+audit['base']+'`。每个替换文件的 SHA256 收录于 `release26b-manifest.json`。独立回放使用 `checkb` 中的单独副本。该副本包含 V25 与此处列出的自协作改动。其他协作分支的结果需另行验证。',
 '## 路线搜索',
 '在连通图上，分别统计装载食材、空手返程和端汤出餐的距离，挑选能减少两名厨师合计往返时间的交接台。对可用交互面较少的地图，在第 3 至第 12 个决策步分批构建第一张图。第二轮搜索等待原有计划完成后再启动。厨师执行新方案前，先从当前状态复算至本局结束，比较能够完成的订单数。隔断图按两边独立的工作时钟搜索补给顺序。',
 '新图独立测试中，V26B 与 V25 首次出现不同动作的最早决策步为 12，计步从 0 开始。遇到在此前已偏离联合计划的队友，后续决策沿用原响应分支。更晚才偏离的队友仍可能受到开局变化影响，本次测试仅衡量自协作。',
 '## 公开地图',
 f"地图 3 的 {p3['total']} 种合法位置和朝向组合全部达到 27 单，其中 {p3['improved']} 种增加 1 单。动作最早在零起算的第 14 步发生变化。",
 f"地图 5 的 {p5['total']} 种组合中，{p5['improved']} 种从 12 单提升到 13 单，其他组合不变。动作最早在零起算的第 30 步发生变化。状态路径和批量调用分别由 `publishable-public.json` 和 `independence26.json` 记录。",
 '若 10 张公开地图等权且每图初始位置和朝向组合等概率，仅计以上两张图的改动，公开自协作平均增加约 0.05269 单。正式测试可能采用不同的初始组合。',
 '## 冻结后的独立配对测试',
 '独立地图编号 150–199 和 400–449。每类地图 20 张，每图 16 局。相邻两局轮换玩家顺序。V25 和 V26B 使用相同地图、初始位置与朝向，两侧都通过独立的 Agent 会话调用 act_batch，每局运行 400 步。',
 '| 地图 | 图数 | 局数 | V25 | V26B | 平均变化 | 提升局 | 退步局 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'+'\n'.join(fmt(label,fresh[k])for k,label in labels.items()),
 f"100 张图中有 {fresh['timings']['positive_maps']} 张的平均成绩提高，{fresh['timings']['negative_maps']} 张下降。在每类内以整张地图为单位分层重抽样 20,000 次，平均变化的 95% 区间为 {lo:+.6f} 至 {hi:+.6f}。区间只描述本地测试中的地图波动。正式 OJ 的地图与队友分布未知。",
 '## 单独复核',
 '从未用于选择策略的多房间地图编号 600–619 用于检查迁移表现。另按交互面数量和连通程度挑选 5 张压力图。下表与上面的 100 张独立图分别统计。',
 '| 地图 | 图数 | 局数 | V25 | V26B | 平均变化 | 提升局 | 退步局 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'+fmt('多房间复核',extra['all'])+'\n'+fmt('压力图',stress['all']),
 '## 运行开销',
 '时间为本机两个角色在同一进程中的合计 CPU 秒数。角色各自保留独立的会话，静态几何缓存可复用。峰值批次为同一决策步两个 act_batch 调用合计，私有内存峰值取整到 MiB。运行期间系统负载有变化，时间仅用于检查余量。',
 '| 组别 | 每图平均 | 每图最高 | 单批最高 | 私有内存峰值 |\n| --- | ---: | ---: | ---: | ---: |\n'+'\n'.join(pressure(label,r)for label,r in [('独立 100 图',fresh),('多房间复核',extra),('压力图',stress)]),
 '配对结果见 `fresh26-paired.json`、`multifinal-paired.json` 和 `hotfinal-paired.json`。批次倒序、重复开局与子批次复核见 `independence26.json` 和 `bridge-invariance.json`。本目录没有提交 OJ。']
 audit_grid=read('grids26')
 assert not audit_grid['duplicates']
 sections.insert(sections.index('## 单独复核'), '另对 100 张开发及探索地图、100 张独立地图、20 张多房间复核地图和 5 张压力地图做旋转、镜像归一化检查。225 张地图中未发现重复布局，记录见 `grids26.json`。')
 if (WORK/'ablation-all26.json').is_file():
    ab=read('ablation-all26')
    if len(ab)==80:
        early=sum(sum(v['early'])for v in ab.values())
        late=sum(sum(v['late'])for v in ab.values())
        assert early+late==sum(sum(v['actual'])for v in ab.values())
        sections.extend(['## 阶段贡献',f'对 80 张连通图重放 V25 原始动作，再单独接入后段搜索，累计多 {late} 单。完整 V26B 在此基础上再多 {early} 单。20 张隔断图通过补给调度额外完成 {fresh["handoff"]["total_gain"]} 单。阶段影响会相互作用，统计按这里列出的接入顺序计算。'])
 if (WORK/'chain26.json').is_file():
    records=read('chain26')
    if len(records)==6:
        sections.extend(['## 连续换图',f'保持进程和模型常驻，连续运行 6 张地图，每张 16 局 400 步，不主动清空缓存。其中 5 张具有独立对照的地图均逐动作一致。单步合计 CPU 最高 {max(r["peak"]for r in records):.3f} 秒，单图合计最高 {max(r["total"]for r in records):.2f} 秒，进程私有内存峰值为 {max(r["memory"][-1]for r in records)} MiB。'])
 if (WORK/'rerun26.json').is_file():
    retry=read('rerun26')
    if all(set(retry.get(j,{}))=={'new','old'}for j in ('171','604')):
        phr=['对初测中基线耗时超过 20 秒且增量超过 5 秒的两张图，固定到相同 CPU 核心作顺序复测，每轮使用独立进程。两版所有动作均与各自原始回放完全一致。']
        for j in ('171','604'):
            old=retry[j]['old']['total']
            new=retry[j]['new']['total']
            phr.append(f'图 {j} 由 {old:.2f} 秒变为 {new:.2f} 秒，增量为 {new-old:+.2f} 秒。')
        sections.extend(['## 慢图复测',''.join(phr)])
 if (WORK/'isolated26.json').is_file():
    isolated=read('isolated26')
    if all(set(isolated.get(j,{}))=={'0','1'}for j in ('495','185','189')):
        entries=[]
        for j in ('495','185','189'):
            r=isolated[j]
            total=r['0']['total']+r['1']['total']
            peak=max(v['peak']for v in r.values())
            memory=max(v['mem']for v in r.values())
            entries.append(f'| {j} | {total:.2f} | {peak:.3f} | {memory} |')
        sections.extend(['## 独立角色复测', '分别在全新进程中载入单个角色，在相同的观测序列上独立重演原始决策。每张地图合计核对 12,800 个动作，逐动作一致。合计 CPU 时间包含两次独立建图，单批峰值和内存峰值取单个角色运行中的最大值。', '| 地图 | 合计 CPU 秒 | 单批 CPU 秒 | 私有内存 MiB |\n| --- | ---: | ---: | ---: |\n'+'\n'.join(entries)])
 sections.extend(['## 配对复现', '在当前目录运行测试脚本，使用单线程 NumPy。V25 回放不设置环境变量 SELFPATH26，使用 `finalpairs26.py` 写入基线数据，再使用 SELFPATH26=checkb 生成 V26B 回放。地图范围采用左闭右开，抽样入口为 `record26.py` 的 scene 函数。额外的 20 张多房间图通过 `multipairs26.py` 生成，参数形式相同。所有诊断脚本仅用于本地评估。'])
 text='\n\n'.join(sections).replace(chr(92)+'\x60','\x60')+'\n'
 (WORK/'verification-v26b.md').write_text(text,encoding='utf-8')
 print('verification-v26b.md',len(text))
if __name__=='__main__':main()






