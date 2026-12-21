# V10 公开多房间反应策略实验

仅测试公开 known-multiroom。用 `../../base` 的冻结 V9-R 当作基线，策略只读取当前回合观察。通过 cache9.applies 检查地板和设施。所有记录均为本地 compact 转移和实际搭档的 act_batch，不代表正式 OJ。

## 结果与判断

同一批开发条件下，先对 10 个旧开发搭档与 balanced、delivery、patient 三个课程贪心搭档做双角色配对。每人 3 个种子，合计 78 对，V9-R 送餐总计 615 单。中间几轮在 7 个学习型搭档的 42 对子集上筛选，基线为 277 单。仅在相同搭档、初始状态、角色和随机种子下计算分差。各轮不可累加。

| 轮次 | 方法 | 对局数 | 相对 V9-R 的净送餐数 |
| --- | --- | ---: | --- |
| 一 | 自主完成取洋葱、中转、装锅、取盘和出餐，或只管左室补货 | 78 | −40 至 −19 |
| 二 | 观察中心通道占用后绕行，在搭档旁边投放 | 42 | −9 至 −5 |
| 三 | 搭档曾取盘时延长供料，保持中心锅循环 | 42 | −39 至 −8 |
| 四 | 比较 21、30、39 等台面的存放优先级 | 42 | −19 至 −9 |
| 五 | 最后一次烹饪窗口按成菜时间选锅 | 78 | −4、0、0 |
| 六 | 根据搭档预测误差、拿料记录提前启用中转 | 78 | −12 至 −5 |
| 七 | 队友持续堵在中心锅前时从东侧进锅 | 78 | −3、−1 |

独立初始条件复核共 52 对，V9-R 总计 400 单。第六轮的 gentle 和 trusted 在开发阶段少 5、6 单，复核多 10、11 单，confirm 在开发阶段少 9 单，复核持平。第七轮两个方案复核多 2、3 单。开发结果和独立种子的改进方向不一致，没有方案能稳定达到每局多送一单的目标。因此建议保留 V9-R 在这张图上的台面顺序和原有控制器，不把这些候选合入正式包。

## 复现

在此目录执行，默认不超过 4 个并发进程。脚本优先读取独立包的 `../../v9/build/lab9.py`，开发目录可回退至同级 lab4-v9。第二批独立种子使用 1025612。输出名重复时会覆盖同名原始记录。

```text
python -E -B play.py base --first 1025400 --count 1 --maps 9 --n 3 --trace --names neural team direct plain rush shared balanced delivery patient quick early flex hold
python -E -B play.py first --first 1025400 --count 1 --maps 9 --n 3 --modes left light supply full --names balanced delivery patient neural team direct plain rush shared quick early flex hold
python -E -B batched.py second --first 1025400 --count 1 --maps 9 --n 3 --modes detour near pass aim --names neural team direct plain shared early flex
python -E -B batched.py third --first 1025400 --count 1 --maps 9 --n 3 --modes fast tight timed ally --names neural team direct plain shared early flex
python -E -B batched.py fourth --first 1025400 --count 1 --maps 9 --n 3 --modes second front low --names neural team direct plain shared early flex
python -E -B batched.py fifth --first 1025400 --count 1 --maps 9 --n 3 --modes final sharp quick --names neural team direct plain shared early flex quick hold rush balanced delivery patient
python -E -B batched.py sixth --first 1025400 --count 1 --maps 9 --n 3 --modes gentle trusted active confirm --names neural team direct plain shared early flex quick hold rush balanced delivery patient
python -E -B batched.py check --first 1025612 --count 1 --maps 9 --n 2 --modes base gentle trusted confirm --names neural team direct plain shared early flex quick hold rush balanced delivery patient
python -E -B batched.py seventh --first 1025400 --count 1 --maps 9 --n 3 --modes limit east --names neural team direct plain shared early flex quick hold rush balanced delivery patient
python -E -B batched.py extra --first 1025612 --count 1 --maps 9 --n 2 --modes limit east --names neural team direct plain shared early flex quick hold rush balanced delivery patient
python -E -B inspect10.py base first second third fourth fifth sixth seventh
python -E -B inspect10.py check extra
```

`summary.json` 记录开发结果，`check.json` 记录独立种子复核。代码中的 `hook.py` 只做开发阶段的策略切换。所有搭档、评测脚本和结果文件都不放入 OJ 包。

