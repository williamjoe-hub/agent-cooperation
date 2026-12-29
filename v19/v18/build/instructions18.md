## 本地复现

在复现包解压目录使用 Python 3.11 和 [依赖清单](requirements-local.txt)。Windows 上可以设置 OMP_NUM_THREADS、MKL_NUM_THREADS、OPENBLAS_NUM_THREADS 各为 1。提交包中只含推理代码与所需参数。评测代理、训练工具和记录均放在复现包中。

### 重建并核对提交

```powershell
python -E -B build/rebuild18.py
python -E -B src/verify.py
python -E -B build/scores18.py
python -E -B build/contrast18.py
python -E -B build/guard18.py
python -E -B build/replays18.py
python -E -B build/notes18.py
```

重建时先还原往期档案，再在 V17 上应用原缓存优化，校验加速版的 SHA-256 后加入 V18 模块。可直接使用随包检查点。运行重建不需要训练。若要在解压目录再次生成完整复现包，运行 `python -E -B build/deliver18.py`。独立解压核验脚本为 `build/audit18.py`。

### 从已冻结的搭档和权重重新评测

```powershell
python -E -B build/run18.py base fresh --workers 5
python -E -B build/run18.py src fresh --workers 5
python -E -B build/run18.py base mix --workers 5
python -E -B build/run18.py src mix --workers 5
python -E -B build/scores18.py
python -E -B build/checkpg18.py 17 18
python -E -B build/repeat18.py
python -E -B build/other18.py
python -E -B build/blind18.py
python -E -B build/hold18.py base src
python -E -B build/outside18.py base src
python -E -B build/contrast18.py
python -E -B build/reserve18.py
python -E -B build/extra18.py base src
python -E -B build/rooms18.py base src
python -E -B build/replays18.py
```

首次运行没有缓存。后续完整评测按提交包、地图、评估脚本与搭档版本复用已完成的地图。上面四个主测试运行课程引擎。其余配合实验使用本地状态转移模拟器。Windows 单核耗时复测可分别运行 `build/pinned18.py`、`build/recheck18.py`、`build/cost18.py`。

### 重新训练

只有重新生成模型或校验双端实现时才需要 g++ 和支持 AVX2 的处理器。建议在单独副本中运行。重新训练会写回检查点，不同编译环境的浮点运算可能影响训练结果。

```powershell
python -E -B build/fit18.py spatial 9 7 4 1 5 --group 2 --cycles 3600 --every 900 --seed 493181 --compile
python -E -B build/fit18.py mix 9 7 4 1 5 6 --group 1 --cycles 3600 --every 900 --seed 491393
python -E -B build/fit18.py layout multiroom bottleneck ring open --group 3 --cycles 4500 --every 1125 --seed 727293
python -E -B build/trainmore18.py league 9 4 7 5 1 --group 2 --cycles 4000 --every 1000 --init 'spatial#-3600' --seed 3753521 --compile
python -E -B build/check18.py 'mix#-3600' 'layout#-4500' 'spatial#-2700' 'spatial#-3600' 'league#-4000' 'league#-3000'
python -E -B build/integrate18.py
```

生成训练地图的种子为 6981250 至 6981441。课程示范训练出的测试搭档由 `build/lab18.py` 生成，示范地图种子为 8615031 和 8615032。主测试的两组新图分别使用 9068311 至 9068312、9068411 至 9068412。两次扩展测试使用 9667731 至 9667738 和 9671351 至 9671358。修订时追加测试使用 9621541 至 9621552。定稿后 16 张多房间图使用 5293863 至 5293878。训练策略梯度测试搭档时可分别给 `checkpg18.py`、`repeat18.py`、`other18.py`、`blind18.py` 和 `reserve18.py` 传入 `train` 参数。

[初版记录](build/ablation/summary.json)与[修订版记录](logs/summary.json)保留同条件比较。初版只作诊断。回放按实际得分挑选有代表性的变化，不能用于估计总体胜率。

