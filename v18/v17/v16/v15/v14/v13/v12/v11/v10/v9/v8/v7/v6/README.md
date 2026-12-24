# Lab 4 协作智能体 V6


## 如何理解这次试验

三套本地试验各有侧重。均先在同一类布局内平均，再让五类等权。综合分按已知自协作、已知交叉、新图迁移 2∶3∶2 计算，新图自协作和交叉各占一半。课程私有搭档和生成图未知。本地对照无法判定是否达到正式 OJ 的 13.038。

| 搭档构成 | 每版局数 | V5 | V6 | 配对变化 |
|---|---:|---:|---:|---:|
| balanced、delivery、patient | 2,240 | 13.5317 | 13.5400 | +0.0083 |
| 三种本地学习型搭档 | 1,920 | 12.1641 | 12.1657 | +0.0016 |
| 规则与早期行为克隆混合 | 1,920 | 12.1798 | 12.1829 | +0.0031 |

- 三种新网络在公开图上的交叉协作从 11.2392 变为 11.2483。新图只用 team 和 hold，迁移从 10.9195 变为 10.9117。1,920 对回合中 63 胜、59 负、1,798 平，两版均无零单。按同图同起点配对重采样 2,000 次，综合差值的 95% 区间为 −0.0082 至 +0.0115。区间包含零，尚不能确认稳定提升。仅使用冻结前未参与选型的 hold 时，公开图均值持平，新图交叉提高 0.0031。
- 早期 neural 与两套生成图的逐局记录在 `logs/legacy6.json`。960 对 neural 交叉回合按局等权，V5 为 7.3729，V6 为 7.3531。对照组有 30 局零单，V6 有 30 局。双击 `compare.html` 可查看净收益与净损失最大的两个实例，抽样规则见 `src/paired6.py`。
- V6 本轮常规 2,240 局、新网络组 1,920 局、旧网络回归 1,920 局，实际共运行 6,080 局。旧网络回归包括公开图 320 局和两套生成图各 800 局。表中第三行混合组复用了第一行的部分公开图回合，也复用了旧网络回归的一部分。请勿将它当作一组新增回合。三组复测还可能有相同的自协作起点。
- 本轮已知图更新了三处动作价值。柜台环道在识别出偏好送餐的搭档后切表，已知交接图在识别出偏好等候的搭档后切表，已知环形图改用数据更多的通用表。狭道绕行取决于近期预测误差、连通性和搭档占位。推理不会加载本地评测搭档，也不使用地图名称、搭档标签或评测种子选择动作。
- 对照档案在 `v5/`，其中保留前几版的复现材料。根目录 `src/` 和 `logs/manifest.txt` 对应 V6。未启用的局部尝试及其记录保存在 `build/alley6`、`cook6`、`feeder6`、`field6` 和 `serving6`。试验结果不能合并到正式评测。

## 复核冻结权重

解压到新的目录，在根目录中执行。推理依赖 Python 标准库和 NumPy。完整实测环境使用 Windows、Python 3.11.15、NumPy 2.2.6、JAX 与 jaxlib 0.6.2、Flax 0.10.6。训练另需支持 C++17 的 g++，本地版本为 MinGW 8.1.0。课程原始说明保留在 `environment.yml` 和 `requirements-simulator.txt`。

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-local.txt
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -B src/freeze.py
python -E -B src/rebuild6.py --quick
python -E -B src/rebuild6.py
~~~

第一条打包命令生成 `oj.zip`。快速检查校验归档摘要与已有权重。完整检查在 build 下从 52 份压缩轨迹和配对选型日志重建三组动作价值，核对每个数组、继承参数以及再打包字节。提交包的 SHA-256 为 `85ed34f95f25d6bde785833c5c1c0447def0ffe24c80bf3c73bbb5d0686458c2`。

## 复算统计和完整测试

先在原始记录上复算。重跑仿真会刷新计时和日志摘要，建议另解压一份用于重跑。检查时不要启用 Python 的 -O 模式。

~~~powershell
python -E -B src/results.py --suite final
python -E -B src/zoo_stats.py
python -E -B src/legacy_stats6.py
python -E -B src/partner_summary6.py
python -B build/charts6.py
~~~

复测需课程模拟器。下列三个 V6 评测可以独立运行。初次测试需编译 JAX，具体时间取决于硬件。Windows 上的单核检查从三套日志挑出单批动作、单条件累计最慢的条件，对同一条件去重，绑定一个逻辑核从 ZIP 载入后复核所有订单。查看 `build/runtime6/results.json` 中的 alerts 和 orders_verified。每次完整重测结束后，再执行上面的统计和图表命令。

~~~powershell
python -E -B src/verify.py
python -E -B src/benchmark.py --suite final --workers 6
python -E -B src/zoo_eval.py --version v5 --workers 7
python -E -B src/zoo_eval.py --version v6 --workers 6
python -E -B src/legacy6.py --workers 5
python -E -B build/runtime6/check.py
python -E -B src/paired6.py
~~~

## 数据采集和选型

已有轨迹可直接用于完整重建。要从头追加 V6 数据，保留 V5 的 roll 和 extraq，按以下顺序在独立目录运行。新网络训练过程和教师构成见 `build/zoo6/README.md`，早期 neural 训练记录见 `logs/neural_training.json`。选型对照使用紧凑模拟器和同起点，hold 保留到 V6 冻结后才测试。

~~~powershell
python -E -B build/zoo6/train6.py --workers 3
python -E -B src/explore6.py --maps 7 9 5 8 4 3 6 0 1 2 --groups 4 5 --n 80 --width 880 --depth 148 --workers 11 --name style6
python -E -B src/context6.py --logs roll extraq style6 --name deliver6 --audit --discount 0.994 --partner 1 --workers 8
python -E -B src/context6.py --logs roll extraq style6 --name patient6 --audit --discount 0.994 --partner 2 --workers 8
python -E -B src/make_values.py --logs roll extraq style6 --name full6 --audit --discount 0.994 --workers 5
python -E -B src/checkq6.py
python -E -B src/train_gate6.py --n 12 --workers 12
python -E -B src/extend6.py --workers 11
~~~

新生成的 build/values6.npz、gate6.npz、special6.npz 分别对应 src/values.npz、gate.npz、special6.npz。逐数组复核后再做版本比较。不要把训练脚本、编译产物和评测搭档放入提交包。





## 冻结后的补充对照

前四个学习型网络的 2,560 对交叉回合在 logs/partner-summary6.json 中按局等权汇总。V5、V6 平均 9.5832 和 9.5746，净少 22 单。此口径专门观察陌生队友的配合，不含自协作。另换第五个网络，用全新训练种子 526290、采样温度 1.03 和 6% 的随机动作，在紧凑模拟器的 360 对回合中，V5、V6 平均 7.5833 和 7.6500，净增 24 单。两种测试应分别解读。以下命令按顺序执行，具体参数和逐局结果保存在各自同目录。

~~~powershell
python -E -B build/adapt6/test.py
python -E -B build/adapt6/test.py --second
python -E -B build/adapt6/summarize.py
python -E -B build/adapt6/guard.py
python -E -B build/adapt6/guard2.py
python -E -B build/progress6/trial.py
python -E -B build/unseen6/check.py all
~~~
