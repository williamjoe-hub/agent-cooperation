# AI3002 LAB4 双人厨房协作强化学习

本包对应冻结策略。主开发集的综合平均订单为 **13.244**，公开图自协作 14.721，交叉协作 11.835，新图迁移 13.880。同一版在另一批新图上迁移为 12.890。没有向 OJ 上传，也没有取得官方成绩。详细的逐局数据见 `logs/`。

## 提交文件

- 赛题推理包仅用 `oj.zip`，解压后根目录有 `submission.py`、五个辅助模块和三个 NPZ 参数文件。推理使用 NumPy 和 Python 标准库。SHA-256 为 `521b98ad24f5ac8e8f726008248a5e5eb412ad2f77e2f52d06fc67e39391d623`。
- `replay.html` 可以本地打开，对比最弱局和相同出生状态下的自协作。无需网络。

## 快速核验

在解压根目录依次执行。仅需要 Python 3.11 和 NumPy 2.2.6。建议关闭外部 PYTHONPATH 并使用干净的解压目录。下文各条路径均相对于复现包根目录。

```sh
python src/rebuild.py
python src/regression.py
```

第一条命令从初版逐回合训练记录重建模型，重放已保存的联合经验做有限时域价值更新，从队友响应记录重建参数，核对各数组，打包并重算三套分数。第二条逐条件对齐改进前后的起始种子，给出零单变化和差值。不同平台的压缩库或换行可能改变 ZIP 字节，可先核对实际参数。最终冻结包的逐文件摘要在 `logs/verify.json`。保留原始数据的副本，避免重跑时覆盖。

## 环境准备

实测 Windows，AMD Ryzen 9 7945HX，Python 3.11.15，NumPy 2.2.6，JAX 和 jaxlib 0.6.2，Flax 0.10.6。使用课程指定的 JaxMARL 提交，课程环境说明另见 `environment.yml` 和 `requirements-simulator.txt`。下列命令适用于 Windows PowerShell。Linux 使用 `python3.11 -m venv .venv` 和 `source .venv/bin/activate`。C++ 搜索需要支持 C++17 的 g++，本机为 MinGW 8.1.0。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-local.txt
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
python -c "import sys,jax,jaxmarl; print(sys.version,jax.devices())"
g++ --version
```

网络不稳定时，可下载[相同提交的归档](https://codeload.github.com/bold-lab-ai/JaxMARL/zip/200a9bd6df9217e7b30fc1e65337ad11c9de0f51)后使用 `python -m pip install --no-deps ./JaxMARL-200a9bd6df9217e7b30fc1e65337ad11c9de0f51`，本机按此方式安装。训练和本地模拟需要 JAX，OJ 无需编译器或 JAX。

## 从头训练

先复现初版四种配置和三个种子的对照。此阶段在 `base` 子目录中运行，得到的 `model.npz` 是最终策略的调度选项模型。`base` 的冻结、测试和汇总脚本只服务于初版。

```sh
cd base
python src/train.py --workers 5
python src/freeze.py --variant AB
python src/evaluate.py --suite ablation --workers 5
python src/evaluate.py --suite final --workers 5
python src/holdout.py --workers 5
cd ..
python -c "import shutil;shutil.copyfile('base/src/model.npz','src/model.npz')"
```

然后检查转移模型、采集公开训练经验，学习联合动作值与分角色响应。各条命令均在复现包根目录执行。训练和评估的进程数可按本机资源调低，首次复现建议逐条运行。

```sh
python src/validate_sim.py --workers 3
python src/offline.py --n 36 --width 3600 --name search --workers 9
python src/offline.py --n 124 --offset 36 --width 1600 --workers 8 --name experience --skip-compile
python src/boost_door.py
python src/boost_relay.py --mode 0
python src/boost_relay.py --mode 1 --n 36 --near --width 20480 --name relay_extra
python src/boost_relay.py --mode 2 --n 25 --near --width 32768 --name relay_final
python src/handoff.py
python src/graph.py --workers 8 --logs search experience door relay relay_extra relay_final handoff
python src/learn.py --workers 15
python src/freeze.py
```

第一批 1,600 条联合轨迹来自通用搜索，后续搜索只增加公开厨房的训练经验。原生编译优化、浮点运算及部分排序对平分候选顺序的处理可能令重新搜索的轨迹有差异。要核对冻结模型，请直接用原始日志运行快速核验。模型训练使用三组种子 17、43、89。训练完整配置和源文件摘要在 `base/logs/train.json`、`logs/graph.json`、`logs/response.json` 和相应训练脚本中。响应阶段每局的原始订单、角色、起始种子与换位记录均见 `logs/response.csv`。

## 正式版本的本地评估

```sh
python src/verify.py
python src/benchmark.py --suite final --workers 10 --no-cache
python src/benchmark.py --suite fresh --workers 5 --no-cache
python src/benchmark.py --suite extra --workers 7 --no-cache
python src/results.py --suite final fresh extra
python src/effect.py --workers 3
python src/effect.py --compare
python src/strangers.py --engine jax --workers 5
python src/cold.py --workers 2
python src/regression.py
python src/build_replay.py
python src/figures.py 54 72 79
```

- `final` 含十张公开地图和五类各两张生成图，生成种子为 7301、7302。每图测试自协作及三个搭档各两个角色，共 140 个条件，每条件 16 局。正式 OJ 为 120 个条件，并非同一套队友和地图。每局 400 步，共享奖励仅计一次。
- `fresh` 使用 13511、13512，共十张新图。与主评估的队友相同。`extra` 使用 9201 至 9206，共三十张，比较自协作与 balanced 双角色。这两组均未加入训练。改进过程中看过两组的中间结果，尤其使用额外图分析了拥堵，不能将其解释为盲测。
- `results.py` 先求条件均值，再平均角色、搭档、同类地图与类别。各类等权。新图迁移为新图自协作与交叉协作均值。综合为公开自协作、公开交叉协作、迁移按 2∶3∶2 加权。图内各条件共享回合重采样索引，种子 2026，重采样 1,000 次。
- `effect.py` 只清零响应价值，对齐主评估 balanced 的 320 局。`strangers.py` 的两个队友是冻结初版和带 8% 噪声的规则厨师。`cold.py` 使用本地紧凑模型，在六个独立进程测推理成本。批量测试可能复用只依赖可见输入的纯函数结果。
- `previous` 仅保存上一次候选与最终策略不同的两个源文件、训练和评估记录。要从头复核候选，可在另一份解压副本中将 `previous/src` 两个文件复制到根目录的 `src`，将 `previous/logs/response.csv` 复制到根目录的 `logs`，执行 `python src/learn.py --export-only` 和 `python src/freeze.py`，再重跑三个 benchmark。上一版参数不要和本次评估日志混用。
- 若中途退出，同样的 benchmark 命令去掉 `--no-cache` 可使用已通过文件和配置摘要校验的整图结果。若使用更多并行进程，测试墙钟时间不能和原机直接比较。

## 来源与边界

课程开发包提供地图生成、参考贪心策略、模拟器适配和参数定义。许可与引用见 NOTICE.txt 及 THIRD_PARTY_LICENSE_JAXMARL.txt。联合状态搜索、价值更新、分散执行、搭档建模和配对实验在此基础上实现。AI 辅助编写和调试代码、运行实验、汇总与撰写，未代替真实的成员间复核。
