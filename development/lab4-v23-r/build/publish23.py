"""Local release only. No network operations."""
from lab23 import *
from package23 import bundle,out
import shutil
F=R/'revised'
def write():
    sig=freeze(F/'src')
    l=F/'logs'
    final=read(l/'confirmation.json')
    stats=read(l/'summary.json')
    assert final['archive']==sig and final['baseline']==freeze(P22/'base')
    for v in stats.values():assert v['archive']==sig and v['baseline']==freeze(R/'base')
    g=read(l/'pg.json')
    assert g['archive']==sig
    data=read(l/'lastpg.json')
    assert data['archive']==sig and data['base']==freeze(R/'base')
    p=data['summary']['all']
    assert p['n']==320 and p['net']==46 and p['zeros']==[28,20]
    assert sum(t['all']['net'] for t in g['summary'].values())==45
    v=read(l/'verify.json');q=read(l/'pinned-fresh.json')
    assert v['archive_sha256']==q['archive_sha256']==sig and q['summary']['alerts']==0
    assert read(R/'logs/replay.json')['digest']==sha(R/'replay.html')
    with zipfile.ZipFile(F/'oj.zip')as z:
        assert not z.testzip()
        size=sum(i.file_size for i in z.infolist())
        total=len(z.infolist())
    # Verify the supplemental rooms and holdout maps do not enter the sole modified branch.
    from dynamics import initial
    with np.load(F/'src/response23.npz')as archive:
        for k in ('hold','rooms'):
            for m in read(R/f'logs/{k}-src.json')['maps']:
                assert all(not np.array_equal(initial(m,1)['objects'],archive['map'+str(i)]) for i in [1,4,6,9])
    def line(label,s):
        return f"| {label} | {s['n']:,} | {s['base']:.4f} | {s['v23']:.4f} | {s['delta']:+.4f} |"
    def tab(x,a):
        return '\n'.join([f'| 指标 | 配对局数 | {a} | V23-R | 变化 |','|---|---:|---:|---:|---:|',
                         line('综合',x['b']),line('公开图自协作',x['public']['own']),line('公开图陌生队友',x['public']['cross']),
                         line('新图自协作',x['new']['own']),line('新图陌生队友',x['new']['cross']),line('新图合计',x['new']['combined'])])
    def ci(z):
        a,b=z['b']['ci']
        return f'[{a:+.4f}, {b:+.4f}]'
    b=final['b']
    fp=final['public']['cross']
    note=f"""# 双人厨房 V23-R

只提交本目录的 [oj.zip](oj.zip)。请保留压缩包结构。训练和验证资料在 [reproduction.zip](reproduction.zip)，本地双屏对照见 [replay.html](replay.html)。

正式目标是综合超过 13.038。V23-R 没有提交到 OJ。用户回传的最好成绩为 12.482，对应包按历史时间推断为 V19，无法凭成绩行核对哈希。每组测试的地图、起点、搭档、双方角色和随机种子在两版之间一致。下表均为本地结果，不能加到正式分数上。

## 锁定策略后，与留存 V19 独立对照

新增三名模仿学习队友 jade、lake 和 ocean，各自用 16 万条示范样本训练。公开图使用三人，新图使用后两人。双方从压缩包单独加载，使用 JAX 引擎完整重跑，各 20 张图、120 个条件，每条件 16 局，每局 400 步。V19 包的 SHA-256 为 {final['baseline']}。

{tab(final,'V19')}

综合配对增量的 95% 区间为 {ci(final)}。逐局共 {b['wins']} 胜、{b['losses']} 负、{b['ties']} 平。公开图陌生队友合计净增 {fp['net']} 单。按地图家族等权后再按任务加权，局数不直接决定综合权重。区间基于固定地图和队友、按图同步重抽 16 个起点的 4,000 次配对自助采样。它不包含更换队友和地图造成的不确定性。

| 公开图 | 配对局数 | V19 | V23-R | 陌生队友变化 |
|---|---:|---:|---:|---:|
{chr(10).join(line(k,t['cross'])for k,t in final['public']['maps'].items())}

| 新图类别 | 配对局数 | V19 | V23-R | 陌生队友变化 |
|---|---:|---:|---:|---:|
{chr(10).join(line(k,t['cross'])for k,t in final['new']['families'].items())}

## 与 V22-S 的开发对照

第一组用 amber、opal 和 slate 测试，第二组混入规则搭档。两组都参与版本选择。V23 和 V22-S 全量测试，V23-R 只改动四张公开图的决策条件。每组重测涉及的 448 局，另外 1,472 局沿用 V23 相同路径的结果。校验见 build/compare23.py。不同组的绝对分数不能横向比较。

### 模仿学习队友

{tab(stats['fresh'],'V22-S')}

### 混合队友

{tab(stats['mix'],'V22-S')}

部分规则搭档仍有轻微损失。公开图 balanced 和 patient 分别变化 −0.0177 和 −0.0062。V22-S 到 V23-R 的自协作分保持不变。

### 策略梯度队友与新图

- 参与选型的三批策略梯度队友共 1,072 局，V23 初版净增 4 单，连续确认版 V23-R 净增 45 单。三批分别为 −10、+18、+37 单。
- 版本固定后额外训练两批策略梯度队友，在五张改动图上跑 320 局，V22-S 和 V23-R 分别交付 1,862 与 1,908 单。零单局由 28 降至 20。单锅、短环、长环、大环、多房间分别变化 +23、+8、+2、−1、+14 单。
- 补充仿真在 16 张新多房间图上测了 192 局，净增 9 单。另取五类各 8 张新图跑 480 局，分区图净增 10 单，多房间净增 4 单，其余三类持平。两组都使用 V23 和 V22-S 直接对照，已检查这些图无法进入 V23-R 唯一改动的分支。

## 策略变化

1. 仅从当前局可见的行为和厨房状态推断搭档习惯。多个动作产生相同结果时合并概率。用 53,424 个历史行为片段训练分类模型，推断规则、两类模仿学习和策略梯度风格。四张公开图要求连续 7 步判断一致，犹豫或停滞时交回原策略。
2. 单锅图重新引入有条件的备料策略，两张环形图加入考虑剩余步数的决策表。多房间图在满足分工条件时隔墙备料，减少进出房间的次数。
3. 新图按连通关系处理分区交接和单通道拥堵。只有长时间无进展且多次受阻才执行脱困动作，降低误抢任务的风险。
4. 实验过偏重最差结果的决策表，部分地图退步，未放进提交包。压缩包仅含推理需要的代码和参数。实现与测试使用了 AI 辅助。

## 核验与复现

提交包共 {total} 个文件，压缩后 {(F/'oj.zip').stat().st_size:,} 字节，展开后 {size:,} 字节。SHA-256 为 {sig}。

源码和 ZIP 已核对 6 张图、双角色、批处理、单局、重置、动作序列和交付数。单逻辑核抽查 {q['summary']['episodes']} 局，订单全部复现。最长单批 {q['summary']['max_wall']['batch']:.3f} 秒，最长单条件 {q['summary']['max_wall']['condition']:.3f} 秒，峰值工作集 {q['summary']['peak_working_set_mib']:.1f} MiB。仅反映本机表现。

将 reproduction.zip 解压至空目录。使用 Python 3.11 和随包依赖。从该目录运行下列命令。重建脚本自动展开打包在内的历史依赖，先重建 V23，再生成最终的 revised/oj.zip。复现目录顶层的 oj.zip 是中间版。

    python -E -B build/rebuild23.py
    python -E -B revised/src/verify.py
    python -E -B build/checkconfirm23.py
    python -E -B build/scores23.py --stage

用已保存的权重重跑独立对照时，按顺序执行以下命令。只做结果复算时，上面的步骤已经足够。

    python -E -B build/confirm23.py v19 fresh --workers 4
    python -E -B build/confirm23.py revised/src fresh --workers 4
    python -E -B build/checkconfirm23.py
    python -E -B build/lastpg23.py

行为建模相关脚本为 build/witness23.py、build/collect23.py 和 build/fit23.py。训练样本和推理参数已保留，重建无需重新训练。额外实验的 C++ 源程序需要 g++。双屏回放以 V22-S 为左侧，V23-R 为右侧，按结果选取 16 局，包含成功和失败样例。逐帧复验可运行 node build/checkviewer23.js。
"""
    (R/'README.md').write_bytes(note.encode('utf8'))
    out.mkdir(exist_ok=True)
    for pth in [F/'oj.zip',R/'README.md',R/'replay.html']:
        shutil.copyfile(pth,out/pth.name)
        assert sha(pth)==sha(out/pth.name)
    copyfile=shutil.copyfile
    copyfile(l/'confirmation.json',out/'logs/confirmation.json')
    (R/'README.md').write_bytes(note.replace('只提交本目录的 [oj.zip](oj.zip)。请保留压缩包结构。训练和验证资料在 [reproduction.zip](reproduction.zip)，本地双屏对照见 [replay.html](replay.html)。','这是复现目录。重建后请使用 [revised/oj.zip](revised/oj.zip)。根目录的 oj.zip 是未经连续确认修正的中间版本。[查看同步回放](replay.html)。').encode('utf8'))
    save(out/'results.json',dict(archive=sig,final=final,development=stats,new_pg=data['summary'],rooms=read(R/'logs/rooms.json'),hold=read(R/'logs/hold.json'),timing=q['summary']))
    print(tab(final,'V19'),flush=True)
if __name__=='__main__':write()
