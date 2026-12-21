# 陌生搭档的任务推断与隔柜传料

所有实验以冻结的 V6 为对照。test7.py 使用紧凑模拟器，双方只读当前回合观测。每个回合的初始状态、两方随机数和座位在分支间一致，两侧轮换，每局 400 步。第三及第五组选择可能隔柜传料的地图，第四组专选环形地图。这些小样本是开发期诊断，按实际订单逐局汇总，不作为正式分数。

## 尝试的改动

- profiles 和 bank 对六个可以互相避让的协作控制器分别预测搭档动作，代入已知的我方动作模拟下一帧，按预测的位置、朝向与手持物计错。对近期误差做指数加权，优于原预测时允许切换。两者误差上限分别为 26% 和 23%，最小证据量不同。第一批 120 对回合多交付 4 单，第二批更换门槛与布局少交付 20 单。两批起点不一样，不能把差异单独归因于门槛。
- mix 和 latent 加入六个独立寻路模型。按搭档手中物品将预测分为空手、洋葱、盘、汤四类，组内误差每次乘 0.976 衰减，另有全局误差每步乘 0.990，向全局预测收缩以免少数偶然动作主导。规划时根据模拟中的搭档手持物选择下一步预测。第二批公开图多交付 7 单，生成图少交付 16 单。第四批仅复测环形图，96 对少交付 15 单。未建议替换。
- source、dest、one 在有多处柜台可以绕过长路时，让靠近洋葱的一方尝试供货，依据柜台洋葱是否被取走判断另一方是否接应。若搭档径直来到洋葱架，或 36 步内没有接应，就退出供货。三个分支分别侧重供货距离、接应距离、单件库存。第三批反映出同一动作对不同搭档可能有相反效果。第五批更换种子，专测多房间图上的 dest。

## 复核

在此目录执行。需要同级工程 lab4-v6，或在 lab4-v7 的 v6 子目录提供相同的冻结 V6 源码、权重、日志和搭档。各批结果只读相应文件即可复算，无须重测。带 --out 的命令会覆盖相应原始结果。

~~~powershell
python -E -B summary7.py
python -E -B test7.py --modes base profiles --out first
python -E -B test7.py --modes base bank mix --maps 0 1 4 5 6 7 9 --families open ring bottleneck multiroom --gen 92702 --offset 9972100 --out second
python -E -B test7.py --modes base source dest one --maps 4 9 --families multiroom --gen 92703 92704 --offset 9576100 --out third
python -E -B test7.py --modes base latent --maps 1 4 6 --gen 92711 92712 92713 --families ring --offset 9987250 --out fourth --n 8
python -E -B test7.py --modes base dest --maps 9 --families multiroom --gen 92726 92734 92749 --offset 9387250 --out fifth --n 6
~~~
第五批多房间的 48 对回合，dest 相对 V6 有 10 胜、14 平、24 负，均值 4.7083 降至 4.3333。两个搭档均退步，并新增一局零单。因此上述原型仅用于研究，不进入提交包。
