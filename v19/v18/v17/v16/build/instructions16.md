## 重建与复测

复现包包含 V15-R 及其历史依赖。建议将它解压到独立短路径，按 [项目环境](environment.yml)与[本地依赖](requirements-local.txt)安装依赖。本地复测使用 Python 3.11.15，课程环境文件指定 Python 3.13.5。推理只使用标准库与 NumPy。下列命令会用冻结权重重新生成同名文件，适合在新解压的副本中运行。

```powershell
python -E -B build/rebuild16.py
python -E -B build/scores16.py
python -E -B build/checkpg16.py stats
python -E -B build/repeat16.py stats
python -E -B build/other16.py stats
python -E -B build/hold16.py stats
python -E -B build/outside16.py stats
python -E -B build/replays16.py
```

若需从头评测，在重建后运行下列命令。Windows 单核脚本仅在相应平台绑定 CPU。完整测试会缓存本次运行中每张图的结果，新的解压目录不带缓存。

```powershell
python -E -B src/verify.py
python -E -B build/run16.py base fresh
python -E -B build/run16.py src fresh
python -E -B build/run16.py base mix
python -E -B build/run16.py src mix
python -E -B build/scores16.py
python -E -B build/checkpg16.py 15 16
python -E -B build/repeat16.py
python -E -B build/other16.py
python -E -B build/hold16.py base src
python -E -B build/outside16.py base src
python -E -B build/pinned16.py
python -E -B build/cost16.py
python -E -B build/replays16.py
python -E -B build/notes16.py
```

## 重跑训练

重建后可在另一份副本运行以下命令。训练使用支持 AVX2 的 CPU 和 g++。编译器与浮点实现会影响训练轨迹。原包核验请用冻结权重。重新训练后的推理包需重新评测。每个训练任务的完整命令参数、种子、训练曲线和运行秒数见 [train](build/train)。

```powershell
python -E -B build/train16.py event 1 4 5 6 7 9 --group 2 --cycles 4000 --every 1000 --compile
python -E -B build/train16.py joint 0 1 4 5 6 7 9 --group 1 --cycles 4200 --every 1050
python -E -B build/train16.py geo open ring bottleneck multiroom --group 1 --cycles 5200 --every 1300
python -E -B build/fit16.py remember 1 4 5 6 7 9 --init 'aid#-2400' --group 2 --cycles 3650 --every 912 --seed 910735 --compile
python -E -B build/fit16.py broaden 1 4 5 6 7 9 --init 'plural#-3300' --group 4 --cycles 3600 --every 900 --seed 680151
python -E -B build/fit16.py route bottleneck multiroom ring open --init 'atlas#-3900' --group 3 --cycles 4900 --every 1225 --seed 14175
python -E -B build/fit16.py crossroute bottleneck multiroom ring open --init 'atlas#-3900' --group 1 --cycles 4900 --every 1225 --seed 458892
python -E -B build/compare16.py 'event*-4000' 'geo*-5200' 'joint*-4200'
python -E -B build/aligned16.py 'remember#-3650' 'broaden#-3600' 'remember#-1824' 'broaden#-1800'
python -E -B build/checkroutes16.py 'route#-1225' 'crossroute#-1225' 'route#-2450' 'crossroute#-2450'
python -E -B build/integrate16.py
```

训练搭档池与地图来源见 [fit16.py](build/fit16.py) 和 [train16.py](build/train16.py)。本轮三位模仿学习测试搭档由 [lab16.py](build/lab16.py) 独立生成。若要重新训练策略梯度测试搭档，可在相应复测脚本后增加 `train` 参数，随后重新计算配对统计。训练与搭档生成均不使用 OJ 私有数据。环境与许可见 [NOTICE](NOTICE.txt) 和 [JaxMARL](THIRD_PARTY_LICENSE_JAXMARL.txt)。OpenAI Codex 参与实现、调试和测试。此目录不含实验报告。

