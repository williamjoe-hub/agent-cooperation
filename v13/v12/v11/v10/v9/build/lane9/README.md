> For the final V9 archive, see universal9.py and build/integrate9.py. The first section describes the short-map trial.

# 隔墙交接实验

提交策略仅需 switch9.py。接入点为 Episode.act 内退出协同计划之后、调用 relay_handoff.response 之前。switch9.response(self, z, obs["remaining"]) 返回 None 时沿用 V8-R。它读取当前局面的可见信息，不保存历史，也不改变预期轨迹一致的双人计划。

## 观察与选择

公开短隔墙中，厨师有时把第四个洋葱放入进度较慢的锅。此时两锅各有两个洋葱，部分陌生队友停留在原地，导致整局无人供货。仅当三个共享柜台、厨师持有洋葱、队友空手、全部台面无物品、两锅均未开始煮且进度不同，才切换到先补满进度领先的锅。若还有可用库存则保持原定动作。

成对测试使用同一初始状态、局种子与队友种子，400 步，按侧别和角色分别核对完成单数。cookend.json 的 13 种队友、双方角色、各 14 局，共 364 对，V8-R 平均 13.157，条件干预平均 13.695。51 对改善，18 对下降，零单由 7 局降至 0 局。增加的 196 单中有 184 单来自 direct，其他队友合计增加 12 单。不据此推断正式 OJ 分数。测试中 direct、shared、quick 属于第二套本地伙伴，其余使用本地伙伴或三种贪心策略。角色 0 和角色 1 都可被置为厨师。

其余实验以定位问题为目的，未选用全局替换。pilot 比较只改厨师与整套重排，public 及 public2 比较短图触发条件。gencook 显示把同一条件扩展到长图仅净增 5 单且多一局零单。fast 以实际取货点调节供货。rate 按煮熟时间和送达时间预测盘子需求，部分网络更好，但总单量下降。meal 尝试在汤即将煮好时移走多余洋葱，同样未能改善整体。rescue 和 look 分别评估空手停滞后的台面重排、记录交接成功位置及移动方向来预测下一次交接。

## 重现

从本目录使用实验 Python 运行以下命令。依赖 lab4-v9/base 和 src、lab4-v8/build 下两套评测伙伴及其权重，以及 lab4-v7/v6 的伙伴库。种子及参数写入每份 JSON 的 args 字段。重新运行的结果另存为 replay_ 前缀文件。

```powershell
$py = '../../../tmp/l4env/Scripts/python.exe'
& $py -B repeat9.py cookend
& $py -B compare9.py replay_cookend.json 10
& $py -B repeat9.py short
& $py -B compare9.py replay_short.json 61
& $py -B repeat9.py confirm
& $py -B compare9.py replay_confirm.json 60
```

模式 0 为冻结的 V8-R，模式 10 为测试用的按库存补满策略。cookend 仅评测短隔墙厨师，因此模式 10 在该测试与 switch9.response 的行为相同。模式 61 直接调用最终模块。模式 60 额外对长图启用选择性台面重排及取货位置预测。compact 模拟环境和本地伙伴仅在评测脚本导入，未引入提交模块。


## 独立复核

short 使用新的种子和 10 种本地学习型队友，直接执行最终的 switch9.response。100 对短隔墙厨师局平均 12.62 提至 13.71，零单 7 局降至 0 局。增加的 109 单中 108 单来自 direct，故收益大小取决于遇到这种停供行为的频率。

confirm 使用 918500 到 918519 共 20 张新图，6 种队友，双侧各 120 对。长图候选模式 60 的供给侧均值 7.417 降到 7.350，厨师侧均值 8.133 降到 8.075。整体零单 12 局减到 9 局，净少完成 15 单，未集成。

long 使用 918530 至 918545 另 16 张隔墙图，独立检验模式 10。96 对厨师局均分 8.240 提至 8.583，零单 4 局降至 3 局。12 对改善，5 对下降。净增 33 单，其中 32 单来自两张图。可选的 universal9.py 将原先的触发条件用于所有双锅隔墙，与 switch9.py 二选一。模式 63 直接调用它。last 在 918560 至 918577 上仅对 65 步后仍未上菜且队友空手超过 25 步的局面尝试重排台面，108 对少 4 单，未集成。
