# AI3002 LAB4 · 双人厨房协作

本地冻结版本为 AB 三种子价值表均值。公开图自协作 11.392 单，与三种开发搭档交叉协作 9.112 单，主评估新图迁移 10.991 单。本地按 2∶3∶2 加权为 10.300 单。此处未使用隐藏教师策略或正式评测种子，没有 OJ 编号。

## 交付内容

- OJ 仅使用 `oj.zip`。根目录只有 `submission.py` 和 `model.npz`。本复现包可重新生成该文件。
- 本地直接打开 `replay.html`，切换自协作和堵路两局，拖动进度条，查看锅状态、动作和朝向。无需服务器或外部资源。

## 快速复核

在解压目录执行。以下三步仅需 Python 3.11 和 NumPy 2.2.6。它们将重建各配置权重、重新打包并汇总已有日志。

```sh
python src/train.py --export-only
python src/freeze.py --variant AB
python src/summarize.py
```

核对 `logs/verify.json` 内的 files_sha256。当前代码为 7f551d1ec5a7f6ba29269e825787528137261bf7a7c675ec81228af19875c930，权重为 a799bd8222adc9b7e6921fe4b61be3b5771a1eccce06bea929dd27c96ce1c761，OJ ZIP 为 ff3d49cc03fbed26f5e06f5e5ab506327fe1c4c6f664278c7e7282c763a435bd。不同压缩实现可能改变容器字节，优先比较解压后文件。请在新的解压目录中重训，以便保留原始证据。

## 从零训练

在本次运行中使用 Windows、AMD Ryzen 9 7945HX、CPython 3.11.15、JAX CPU、NumPy 2.2.6。推荐创建独立环境。下列第一段适用于 Windows PowerShell。Linux 可用 `python3.11 -m venv .venv` 和 `source .venv/bin/activate`。本地实际版本清单为 requirements-local.txt，课程原始环境另见 environment.yml 和 requirements-simulator.txt。开发环境和 OJ 的推理环境分开。推理无需 JAX。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-local.txt
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
python -c "import sys, jax, jaxmarl; print(sys.version, jax.devices())"
```

如 Git 下载不稳定，可下载同一提交的 [源代码 ZIP](https://codeload.github.com/bold-lab-ai/JaxMARL/zip/200a9bd6df9217e7b30fc1e65337ad11c9de0f51)，解压后运行 `python -m pip install --no-deps ./JaxMARL-200a9bd6df9217e7b30fc1e65337ad11c9de0f51`。本机使用该方式。勿更换模拟器提交。常规安装依赖需要网络，训练完成后的推理不联网。

```sh
python src/train.py --workers 5
python src/freeze.py --variant AB
python src/evaluate.py --suite ablation --workers 5
python src/evaluate.py --suite final --workers 5
python src/holdout.py --workers 5
python src/stress.py
python src/traffic_test.py --workers 5
python src/verify.py
python src/summarize.py
python src/figures.py 120 128 136
python src/build_replay.py
```


```sh
python src/evaluate.py --suite replay --map known-multiroom --partner delivery --role 0 --episode 3
python src/dev_run.py --map cramped_room --policy submission --partner greedy --role 0 --episodes 16 --output logs/dev-role0.json
```

## 审核路线

1. `src/train.py` 的 Bandit 在十种公开地图上下文中运行 12 轮，上层选项先随机试遍再按 UCB 探索。每轮三个整局用 0.4、0.3、0.3 加权更新回报均值。三种子分别为 17、43、89。对应 `logs/train.json`、`train.csv` 和 `curves.csv`。每局 400 联合步，团队奖励只记一次。
2. `src/submission.py` 的 choose 根据九个可见几何特征和冻结价值表选调度。Controller 实现姿态图搜索、拿盘、选锅、窄路避让、预备食材和柜台交接。回合控制器各自持有历史，静态缓存只包含地图与路径。策略确定性执行，不读取队友编号。
3. `logs/ablation.json` 比较随机、原版规则、六个固定策略、四种配置各三个种子与组合平均模型。reused_from 标记相同调度、开关与实验条件的复用记录。所有回合分别存储订单。三种子波动用样本标准差，单条件波动用 16 局总体标准差。
4. `logs/final.json` 保存实际 Agent 双角色评估与计时。新图每类用 7301、7302，前五张经典图用规定起点，生成图随机出生，所有条件奇数下标交换起点。每张图包含 self 及三种规则队友的双角色，合计 140 条，课程隐藏测试为 120 条。评估编号 i 对应环境种子 80000000 + 1000i + j，j 为 0 至 15，两个角色的随机种子再分别加 100、200。三类得分逐层平均，`logs/summary.json` 的 final.b 为本地综合结果。D 仅比较 self 与 balanced。
5. `logs/failure.json` 保存最弱主条件的完整观测和动作。另有 `stress.json` 对比备盘阈值，`holdout.json` 测试生成种子 9201–9206 的 30 张图，`traffic.json` 比较多房间退让。后两种修正未写入冻结提交。本地诊断脚本 traffic_test.py 只在自己的控制器函数返回时记录自身选定的目标，不读模拟器内部状态。
