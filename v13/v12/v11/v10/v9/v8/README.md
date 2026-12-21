# Lab 4 协作智能体 V8-R

推荐实测的文件为 `refined/oj.zip`，共 28 个根目录文件。SHA-256 为 `ae8727991075847d04bd094c8af6c8866d5ab63d9423ba27aaaaf3d30efff260`。根目录的 `oj.zip` 保留初版 V8，`base/oj.zip` 是 V7-S，三个包各自独立。复现压缩包解压后可按下文指引重建。OJ 只用推荐的单个推理 ZIP。


## 同图、同队友和同起点的比较

| 组别 | 公开自协作 | 公开交叉 | 新图自协作 | 新图交叉 | 迁移 | 综合 | 综合变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 独立复核 | 14.8958 → 14.8958 | 10.0757 → 10.1319 | 15.2562 → 15.3062 | 9.9812 → 9.9828 | 12.6187 → 12.6445 | 12.1795 → 12.2109 | +0.0315 |
| 首轮诊断 | 14.9083 → 14.9083 | 10.1201 → 10.1951 | 15.3375 → 15.3688 | 10.8641 → 10.8641 | 13.1008 → 13.1164 | 12.3398 → 12.3764 | +0.0366 |
| 原有搭档 | 14.9208 → 14.9208 | 11.2889 → 11.3479 | 12.4500 → 12.5063 | 9.3734 → 9.3797 | 10.9117 → 10.9430 | 12.2188 → 12.2531 | +0.0342 |

每格左侧为 V7-S，右侧为 V8-R。五类地图等权，公开自协作、交叉与迁移按 2/7、3/7、2/7 加权。迁移自协作和交叉各占一半。独立测试的配对差值区间为 +0.0135 到 +0.0483，在图内按起点配对重采样 4,000 次。该区间只反映固定搭档和地图下的回合波动。

- 独立复核用了第二批新训练的 quick、shared、direct，生成图种子 757370、757371。两版从各自 ZIP 独立运行，20 张地图，120 个条件，每条件 16 局，每局 400 步。交叉协作的增益集中在公开瓶颈图。新图与陌生搭档的均值变化区间跨零。
- 首轮诊断使用 early、flex、plain 和种子 697119、697120。V8 初版的首轮独立测试失分后，这批数据用于排查问题。原有搭档使用 rush、team、hold 和新图种子 64401、64402。两组仅用于分析。各组 V8-R 从 ZIP 重测受影响的两张隔墙图和两张多房间图，共 384 局。其余 1,536 局根据精确布局与模块差异核对后沿用初版。V7-S 原有组对照在 v7/stable 下可复算。
- `logs/summary.json` 保留 V8 初版两套结果。`logs/final.json` 为修正后三套结果，键 repeat、blind、prior 分别对应独立复核、首轮诊断和原有搭档，列 base、v8 分别为 V7-S 和 V8-R。请按同一行作配对比较。
- 双击 `compare.html` 逐步对比两局开发回放。每张图对旧版 neural 固定角色 0 各取 12 对，在隔墙图中选改善最大的一对，在瓶颈图中选退步最大的一对。

## 主要策略与限制

- V7-S 的历次强化学习训练与消融保存在 v7/。V8 针对每种布局用配对订单回报估计响应选项的收益，开发组每一种搭档均不能下降且平均收益超过 0.15 单才部署新选项。已知瓶颈图入选。新的供货和搜索模块由本组代码实现，测试网络不进入推理包。
- 隔墙厨房按锅、台面和持物分配供货。等待盘子的搭档在汤熟时持续空手，触发把盘子移到靠锅的交接格。短隔墙供货侧复核对 plain 提升较多，其他六个开发搭档合计少送 17 单，另测三个规则搭档合计少送 9 单。见 build/relayfix/README.md。
- 新图自协作增加跨柜接力、直接补料和隔墙暂存。双方仍同步时才重算，精确模拟到终局，订单增加才换路线。多房间图的独立绕路和死角退让限于供料及送餐成本较高、通道狭窄的场景。详见 build/transfer8、build/gener8、build/fixpass 和 build/handoff8。build/extend8 保留环图的负结果。
- 从最终 ZIP 在一个逻辑核上重放 64 局，最长单批 0.660 秒，最长单条件 14.015 秒，峰值工作集 210.09 MiB，0 项超限。另见 logs/final-verify.json 的双向、重置、批量与单局一致性检查。本地计时受主机负载影响。

## 环境与重建

复现包解压到一个新目录。环境为 Windows、Python 3.11.15、NumPy 2.2.6、JAX 0.6.2。OJ 推理仅需 Python 标准库、NumPy 和 ZIP 自有文件。以下命令从复现包根目录执行。

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r v7/v6/requirements-local.txt
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
python -E -B build/rebuild8.py
python -E -B build/scores8.py
python -E -B build/scores8.py --final
~~~

build/rebuild8.py 重建 V7-S、V8 和 V8-R，检查逐文件摘要与 ZIP 的 SHA-256。保留原始记录时直接重算统计，不必训练测试搭档。

## 重新运行

在副本执行完整评测，避免覆盖原始计时。单核脚本使用 Windows 进程亲和性。以下按顺序执行。若有需要可下调 workers。缓存位于 build/cache 和 build/repeat/cache，按归档和评测依赖摘要区分。

~~~powershell
python -E -B src/verify.py
python -E -B refined/src/verify.py --output logs/final-verify.json
python -E -B build/run8.py base blind --workers 4
python -E -B build/run8.py src blind --workers 6
python -E -B build/run8.py src prior --workers 5
python -E -B build/pinned8.py --base
python -E -B build/pinned8.py
python -E -B build/final_eval.py
python -E -B build/repeat/run8.py base blind --workers 8
python -E -B build/repeat/run8.py src blind --workers 8
python -E -B build/repeat/pinned8.py
python -E -B build/replay8/replay8.py
python -E -B build/scores8.py
python -E -B build/scores8.py --final
~~~

要重新训练两批搭档，依次运行 build/lab8.py 与 build/repeat/lab8.py 后重新评测。两批初始化、教师动作配比和导航网络存在差异，但共享部分特征和教师来源。初版和上一版使用过的训练模型、仿真源、说明与许可证在 v7/ 中。

## 复现实验筛选

需要 C++17，原环境为 MinGW g++ 8.1.0。离线稀疏图的中间权重不打入复现包。第一条重做八张图的候选生成。第二条测试预生成表，后面的对照通过整局交付筛选替代控制器，另有固定柜台补料实验。早期另两批试验在断开的非对称图访问不可达路径而中止，未用于选型。完成的对照先核查几何连通性。其他实验命令见各子目录 README。

~~~powershell
python -E -B build/learn8.py --n 660 --width 66 --depth 96 --iterations 460 --workers 3 --map 9 7 6 4 1 5 3 0
python -E -B build/trial8.py first --maps 9 7 6 4 1 5 0 --workers 4
python -E -B build/trial8.py fourth --maps 7 9 1 4 6 --workers 5 --partners team neural rush --modes 0 14 10 --n 12 --offset 9417200
python -E -B build/trial8.py verify --maps 7 1 --workers 2 --partners team neural rush hold balanced patient delivery --modes 0 10 --n 12 --offset 9461450
python -E -B build/trial8.py stock --maps 4 9 6 --workers 3 --partners team neural --modes 0 40 41 42 44 46 --n 5 --offset 9453100
python -E -B build/trial8.py gen --maps 10 11 12 13 14 15 16 17 18 19 --workers 4 --partners team neural --modes 0 10 --n 3 --offset 9447500
python -E -B build/integrate8.py
python -E -B build/refine.py
~~~
