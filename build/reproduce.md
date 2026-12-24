## 复现方法

在复现包根目录使用 Python 3.11。依赖见 requirements-local.txt、requirements-simulator.txt 与 environment.yml。实测机器为 Windows CPU 环境，OMP_NUM_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS 均为 1。建议训练、课程引擎评测和冷启动测试分开运行。

### 从冻结文件重建

解压目录中执行下列命令。第一条会恢复历代依赖并校验 V18 的摘要，随后用相同的冻结权重重建 V19。第二条检查源码和提交包。若单独分发提交文件，只需要根目录的 oj.zip。

~~~powershell
python -E -B build/rebuild19.py
python -E -B src/verify.py
~~~

### 重新评测

~~~powershell
python -E -B build/run19.py base fresh --workers 5
python -E -B build/run19.py src fresh --workers 5
python -E -B build/run19.py base mix --workers 5
python -E -B build/run19.py src mix --workers 5
python -E -B build/scores19.py
python -E -B build/checkpg19.py 18 19
python -E -B build/repeat19.py
python -E -B build/other19.py
python -E -B build/blind19.py
python -E -B build/reserve19.py
python -E -B build/final19.py
python -E -B build/locked19.py
python -E -B build/hold19.py base src
python -E -B build/outside19.py base src
python -E -B build/rooms19.py base src
python -E -B build/lastrooms19.py base src
python -E -B build/newrooms19.py base src
python -E -B build/contrast19.py
python -E -B build/replays19.py
~~~

主测试由课程引擎完成。新图种子分别为 8191351 至 8191352 和 8191451 至 8191452。扩展测试使用 5896141 至 5896148 和 5881371 至 5881378。多房间专项检查使用 3829543 至 3829558，追加的 24 张图用 4512991 至 4513014，最终冻结后检查的 16 张图用 9376201 至 9376216。扩展检查的起点、搭档、种子和每局结果均在日志内。Windows 单核复测可运行 build/isolate19.py、build/recheck19.py、build/cost19.py。复测中的运行时间取决于本机负载。

### 从 V18 检查点继续训练

建议在复现包的副本中执行。需要 g++、C++17、支持 AVX2 的 CPU。下面的命令会替换模型和训练记录。编译器与硬件差异可能导致重新训练后权重发生变化。归档保留推理用的冻结状态表和网络，重建原始提交无需重训。

~~~powershell
python -E -B build/corpus19.py 6
python -E -B build/class19.py
python -E -B build/learn19.py tidysafe 1 5 7 9 4 6 --cap 620000 --groups 2 1 --target .83 --gamma .991 --compile --workers 5
python -E -B build/more6.py
python -E -B build/fit19.py guard 9 7 1 4 5 --group 2 --cycles 3800 --every 475 --seed 489356 --init 'league#-4000' --compile
python -E -B build/fit19.py hall multiroom bottleneck ring open --group 3 --cycles 3200 --every 400 --seed 854236 --init 'layout#-4500'
python -E -B build/check19.py
python -E -B build/integrate19.py
~~~

先求解稀疏状态表，再用 more6.py 生成已知环形图的额外识别样本。PPO 的通用地图使用种子 7110580 至 7110899。训练搭档来自历史版本，选型和复测使用不同种子的冻结搭档。V19 的模仿学习搭档由 build/lab19.py 生成。需要重新生成策略梯度搭档时，给对应的测试脚本加 train 和 prepare 两个参数。重新训练、重新评测后需更新评测记录，再运行 build/notes19.py 与 build/deliver19.py。运行 build/audit19.py 会将复现包解压到临时目录，检查提交摘要和各汇总表。

本次开发使用了 AI 辅助编程、实验设计、调试和结果整理，课程报告可据实说明。正式 OJ 成绩和提交编号待实际提交后填写。



