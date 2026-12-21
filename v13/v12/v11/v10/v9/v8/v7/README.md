# Lab 4 协作智能体 V7 与 V7-S


- **推荐先实测 V7-S**，文件为 `stable/oj.zip`，SHA-256 为 `636e2b4291de1396425d5dd9145e827be8df0dabb9489b4b19c1ab8916b11406`。复现包解压后，按下文命令生成两个 ZIP。交给 OJ 时只上传所选版本的一个 oj.zip。
- 最初冻结的 V7 在根目录 `oj.zip`。根目录有 submission.py，推理只需 NumPy、Python 标准库和包内自有模块。SHA-256 为 `011e67d4dec81551bd1a57470dcd35a9d027eecf1aa75ea04851251acaca41e0`。
- 双击 `compare.html` 查看同起点两版自协作。种子 971120 的第 14 单在第 399 步完成，种子 971122 的两版都完成 14 单。紧凑模拟器回放和主评测分开记录。

## V7-S 的两处调整

训练和评测顺序为 V5、V6、V7、V7-S。初版 V7 的公开图交叉项下降。查看初版结果后，依据开发日志对两处策略收紧筛选。

- forced_coord 的开发样本中，两局贡献了 32 单增益中的 25 单。若前两局最大增益合计超过净增的一半，恢复 V6 动作价值表。
- known-multiroom 的分工预测在一种网络上退步，移除该图对应的切换权重。其他地图、递盘路线和推理代码全部保留。

| 版本 | 自协作 | 学习型交叉 | 新图迁移 | 学习型综合 | 规则型综合 |
|---|---:|---:|---:|---:|---:|
| V5 | 14.7958 | 11.2392 | 10.9195 | 12.1641 | 13.5317 |
| V6 | 14.7958 | 11.2483 | 10.9117 | 12.1657 | 13.5400 |
| V7 | 14.9208 | 11.2299 | 10.9117 | 12.1935 | 13.5954 |
| V7-S | 14.9208 | 11.2889 | 10.9117 | 12.2188 | 13.5936 |

前三列属于学习型测试，规则型搭档独立计分。V7-S 直接从 ZIP 加载，复测两张图上变化的 512 局。经完整图形匹配和权重、代码核验后，复用 3968 局未改条件。相较 V5，学习型综合差值为 +0.0548，配对自助法区间 0.0280 至 0.0795。筛选参考了原测试表现，区间未校正筛选偏差。

新种子仅用于复查两张改动图。256 对中 V7-S 相比 V7 净增 24 单，50 胜、165 平、41 负。按网络分别为 team +62, rush -3, hold -6, neural -29。第五个带噪声网络在紧凑模拟器公开图上的 120 局均值为 10.1750。这些结果只适用于本地测试。


## V7 原版结果

### 三种学习型搭档的本地综合测试

公开图 10 张，各测自协作、rush、team、hold 双角色。新图按种子 64401、64402 从五种地图族各生成两张，测试自协作和 team、hold 双角色。每条件 16 局，每局 400 步。每版 120 个条件，1,920 局。按地图族等权后，三项权重分别是 2/7、3/7、2/7。新图自协作和交叉各占一半。

| 项目 | V5 | V6 | V7 | 相对 V5 |
|---|---:|---:|---:|---:|
| 已知图自协作 | 14.7958 | 14.7958 | 14.9208 | +0.1250 |
| 已知图学习型交叉 | 11.2392 | 11.2483 | 11.2299 | -0.0094 |
| 新图自协作 | 12.4500 | 12.4500 | 12.4500 | +0.0000 |
| 新图交叉 | 9.3891 | 9.3734 | 9.3734 | -0.0156 |
| 新图迁移 | 10.9195 | 10.9117 | 10.9117 | -0.0078 |
| 综合平均 | 12.1641 | 12.1657 | 12.1935 | +0.0295 |


### 其他对照

- 三规则组 140 条件共 2,240 局。V5、V6、V7 综合分别为 13.5317、13.5400 和 13.5954。V7 的自协作、交叉、迁移分别为 14.8958、12.4354、14.0349。新图种子为 7301、7302。
- 早期 neural 的 320 局公开图按五类等权，V5、V6、V7 为 9.3177、9.3031、9.5177。三套 JAX 测试共 4,480 局。以旧 neural 和三种新网络共 1,920 对纯交叉回合另做逐局等权统计，V7 对 V5 为 233 胜、1505 平、182 负，净变化 +34 单。
- 另取 V6 后期重新训练的第五个网络，紧凑模拟器公开图 120 局，V5、V6、V7 单局等权为 9.9500、9.9583、10.0917。仅供补充验证，未合入主评测。
- 并行评估中出现超时警报。首轮验证狭小厨房有一次用时约 123 秒，保留在 build/verify7.txt。降并发后完整复跑验证，结果见 logs/verify.json。将最慢单批、最慢单条件及该狭小厨房角色从 ZIP 载入并绑定一个逻辑核，逐局订单吻合。单核最慢加载 0.335 秒、单批 0.688 秒、单条件累计 9.778 秒，0 项超限。课程限制分别为 30、5、120 秒。线上机器、容器调度与整场耗时仍有不确定性。

## V7 训练与验证

离线双人路线和动作价值以实际环境交付为主目标。V6 中的强化学习过程、早期方法和独立搭档训练数据见 v6/README.md。新路线的联合搜索及重放见 build/self7，动作价值的两轮图扩展、480 层平滑迭代和 176 层风险校正见 build/graph7。在三轮开发比较中，最终选用平滑表的布局为 known-bottleneck，选用校正表的布局为 known-multiroom 与 forced_coord。分工预测见 build/orbit7，六种控制器只在训练选中的三张布局上按本回合可见行为切换。其他布局继续使用原方法。未采用的分持有物意图识别和主动供货实验见 build/expert7。

在新的空目录中解压复现包，使用 Windows、Python 3.11.15、支持 C++17 的 MinGW g++ 8.1.0。环境依赖和许可证沿用 v6/。推理不需要 JAX。精确复测使用 JAX 0.6.2、NumPy 2.2.6，JaxMARL 固定到开发包版本。

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r v6/requirements-local.txt
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
python -E -B src/freeze.py
python -E -B build/recheck7.py
python -E -B build/rebuild7.py
~~~

前两条项目命令重建并逐字节检查 OJ 包。完整重建依据已有轨迹和开发选型记录重新生成模型，逐数组比较继承参数和新增权重。无需重复收集训练数据。要从头搜索和重做开发选型，先在独立目录按 build/self7/README.md、build/graph7/README.md 运行各实验，再执行以下分工预测候选比较。

~~~powershell
python -E -B build/orbit7/run.py mix --workers 7 --n 6 --chunk 3 --maps 9 7 5 4 6 3 --modes v6 filtered mix align
python -E -B build/orbit7/run.py align --workers 7 --n 10 --chunk 5 --maps 9 7 5 4 6 3 0 1 --modes v6 align mix --gen 93531 93532 --families multiroom bottleneck ring open --seed 9730123
python -E -B build/orbit7/run.py check --workers 5 --n 12 --chunk 3 --maps 0 5 6 9 --modes v6 align --seed 9760123
python -E -B build/orbit7/choose7.py
~~~

完整复测如下。运行时会更新计时与日志摘要，推荐先保留原包。建议在系统空闲时运行，内存不足时下调 workers。单核计时脚本使用 Windows 进程亲和性。

~~~powershell
python -E -B src/verify.py
python -E -B build/evaluate7.py --workers 6
python -E -B build/scores7.py
python -E -B build/novel7.py
python -E -B build/runtime7.py
python -E -B build/check_latency7.py
python -E -B build/replay7.py
~~~

## 重建和复核 V7-S

先按上面的环境步骤运行 src/freeze.py 和 build/recheck7.py。只需重建提交包时运行下面第一条命令，依据随包保留的评测日志复算只需再运行第二条。第三条独立重建并验证两张图的源码和压缩包行为。

~~~powershell
python -E -B build/polish7.py --rebuild
python -E -B build/stats_polish.py
python -E -B build/check_stable.py
~~~

要在本机完整重跑附录 G，先完成 V7 的复测，再执行以下命令。此过程更新 stable/ 日志。

~~~powershell
python -E -B build/polish7.py --workers 6
python -E -B build/stats_polish.py
python -E -B build/check_stable.py
python -E -B build/novel_stable.py
python -E -B build/runtime_stable.py
~~~



~~~powershell
python -E -B build/scores7.py
python -E -B build/chart7.py
~~~
