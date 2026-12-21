# 公开图 known-ring 的双人搜索

仅针对第 6 号图（下标从 0 开始）。用双人动作广度优先搜索优化交付时间。合并朝向不影响下一次交互的状态，按相同状态下的最高累计交付数去重，落后过多则剪枝，因此搜索没有提供全局最优证明。开放第 30 格中转台后，16 单从第 411 步提前到第 390 步。第二个候选约束开场，16 单在第 391 步完成。各自交换两名玩家的角色，得到四条候选。

sync12.py 尽可能保留原计划的前 8 步。在炉灶点火之前，匹配手持物、灶台与台面状态，再做短距离双人避碰寻路到候选轨迹。后续首次非等待动作为交互时，接入点必须保持朝向。若 400 步内无法接入，沿用原计划。

## 复核

从 lab4-v12/build/layout12 运行，Python 需要 NumPy，依赖 lab4-v12 下的 base、src 和 public-maps.json。

```powershell
$env:PYTHONPATH='../../base;../../src'
python -B packrev.py
python -B audrev.py
```

packrev.py 通过 pack12.py 读取 win6.dat 和 out6-2.dat。缺失时读取已保存的 runs12.json。audrev.py 比较旧版与新版，在 16×15×4×4 个双人初始状态逐步回放，输出 cycle6.json。3840 个起点全部从 15 单提升到 16 单，前 7 步均相同。该测试只反映本地自协作。

若需重新搜索，先运行以下命令，再重新打包和复核。

```powershell
$env:PYTHONPATH='../../base;../../src'
g++ -O3 -march=native -std=c++17 -I../../v11/v10/v9/v8/v7/v6/src bfs.cpp -o bfs.exe
g++ -O3 -march=native -std=c++17 -I../../v11/v10/v9/v8/v7/v6/src rev.cpp -o rev.exe
python -B launch.py 6 16 415 1
Copy-Item -LiteralPath out6-1.dat -Destination win6.dat
python -B rev.py 6 16 410 2
```

## 未采用的结果

runs12.json 保留各实验的日志与末条路径。coord_ring 19 单用 404 步，counter_circuit 17 单用 409 步，forced_coord 19 单用 412 步，均超过 400 步限制。没有据此推断这些地图的理论上限。

