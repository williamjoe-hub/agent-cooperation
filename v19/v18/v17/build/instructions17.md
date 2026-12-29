## 重建与复测

复现包包含 V16 及其历史依赖。建议将它解压到独立短路径，按 [项目环境](environment.yml)与[本地依赖](requirements-local.txt)安装依赖。本地复测使用 Python 3.11.15，课程环境文件指定 Python 3.13.5。推理只使用标准库与 NumPy。下列命令会用冻结权重重新生成同名文件，适合在新解压的副本中运行。

```powershell
python -E -B build/rebuild17.py
python -E -B build/speed17.py
python -E -B build/fasttest17.py fresh stats
python -E -B build/fasttest17.py mix stats
python -E -B build/scores17.py
python -E -B build/checkpg17.py stats
python -E -B build/repeat17.py stats
python -E -B build/other17.py stats
python -E -B build/blind17.py stats
python -E -B build/hold17.py stats
python -E -B build/outside17.py stats
python -E -B build/contrast17.py
python -E -B build/replays17.py
```

若需从头评测，在重建后运行下列命令。Windows 单核脚本仅在相应平台绑定 CPU。完整测试会缓存本次运行中每张图的结果，新的解压目录不带缓存。

```powershell
python -E -B src/verify.py
python -E -B build/run17.py base fresh
python -E -B build/run17.py src fresh
python -E -B build/run17.py base mix
python -E -B build/run17.py src mix
python -E -B build/scores17.py
python -E -B build/checkpg17.py 16 17
python -E -B build/repeat17.py
python -E -B build/other17.py
python -E -B build/blind17.py
python -E -B build/hold17.py base src
python -E -B build/outside17.py base src
python -E -B build/pinned17.py
python -E -B build/cost17.py
python -E -B build/recheck17.py
python -E -B fast/src/verify.py
python -E -B build/rapid17.py
python -E -B build/fastcold17.py
python -E -B build/fasttest17.py fresh 10
python -E -B build/fasttest17.py mix 8
python -E -B build/contrast17.py
python -E -B build/replays17.py
python -E -B build/notes17.py
```

## 重跑训练

重建后可在另一份副本运行以下命令。训练使用支持 AVX2 的 CPU 和 g++。编译器与浮点实现会影响训练轨迹。原包核验请用冻结权重。重新训练后的推理包需重新评测。每个训练任务的完整命令参数、种子、训练曲线和运行秒数见 [train](build/train)。

```powershell
python -E -B build/fit17.py belief 1 4 5 6 7 9 --init 'remember#-3650' --group 2 --cycles 2400 --every 600 --seed 372542 --compile
python -E -B build/fit17.py dual 1 4 5 6 7 9 --init 'broaden#-3600' --group 1 --cycles 2700 --every 675 --seed 376911
python -E -B build/fit17.py wild open ring bottleneck multiroom --init 'route#-1225' --group 3 --cycles 2800 --every 700 --seed 716475
python -E -B build/conveyor17.py demand 2 8 handoff --group 3 --cycles 4100 --every 1025 --seed 171378 --compile
python -E -B build/conveyor17.py train 2 8 handoff --group 1 --cycles 4100 --every 1025 --seed 953383
python -E -B build/conveyor17.py command 2 8 handoff --group 0 --cycles 3800 --every 950 --seed 31758
python -E -B build/check17.py 'belief#-1800' 'belief#-2400' 'dual#-2700' 'wild#-700' 'wild#-2800'
python -E -B build/checkshelf17.py 'demand#-1025' 'train#-1025' 'command#-950' 'demand#-2050' 'train#-2050'
python -E -B build/integrate17.py
python -E -B build/speed17.py
```

可选的经验状态图实验在训练后用 `python -E -B build/atlas17.py 1 7 9 4 5 6 --workers 5 --compile` 重跑。最终包没有依赖状态图。模仿队友由 `build/lab17.py` 生成，运行会更新测试清单。策略梯度队友可通过上述四个相关验证脚本的 `train` 参数从头生成，首组使用 `checkpg17.py train 16 17`。重新训练队友后必须在同一组新权重下重新评估两版。
