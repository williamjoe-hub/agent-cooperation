# 双人厨房协作开发

当前基线是 **V19**。根目录的 [oj.zip](oj.zip) 与 [推理源码](src) 逐文件对应，校验信息见 [集成记录](logs/integration.json)。仓库保留训练依赖及历史版本。文档中的实验表格均为本地结果。

| 任务 | 入口 |
| --- | --- |
| 查看对局 | 下载后打开 [replay.html](replay.html)，可离线对照两版策略。分文件页面见 [index.html](index.html) 与 [viewer.js](viewer.js)。 |
| 修改推理策略 | [智能体入口](src/submission.py) · [队友行为统计](src/sign19.py) · [决策逻辑](src/play19.py) · [路线查询](src/flow19.py) |
| 继续训练 | [状态表训练](build/learn19.py) · [策略训练](build/fit19.py) · [检查点](build/train) · [集成脚本](build/integrate19.py) |
| 比较结果 | [说明](README.md) · [主测试](logs/summary.json) · [扩展检查](logs/contrast.json) · [包验证](logs/verify.json) |
| 历史版本 | [V18](v18) · [V17 加速版](v18/v17/fast) · [V16](v18/v17/v16) · [V15-R](v18/v17/v16/v15) · [V14 及更早版本](v18/v17/v16/v15/v14) · [V1–V4](../history) · [课程起始代码](../starter) |

## 核对基线

在短路径下克隆仓库，按 [本地依赖](requirements-local.txt) 和 [模拟器依赖](requirements-simulator.txt) 配置 Python 3.11。以下命令在根目录运行。前两条利用保存的逐局记录重新计算统计量。第三条检查源码、压缩包和批量动作是否一致。

~~~text
python -E -B build/scores19.py
python -E -B build/contrast19.py
python -E -B src/verify.py
~~~

## 开发与打包

建议在自己的分支上修改。增加推理模块或模型时，同步更新 [文件清单](src/manifest.txt)，然后运行以下命令。

~~~text
python -E -B src/freeze.py
python -E -B src/verify.py
~~~

重建基线请在干净副本中运行 `python -E -B build/rebuild19.py`。该脚本会根据历史依赖和冻结权重重新生成提交包，并覆盖部分源码。需要长期保留的策略调整请同步到相应的开发文件和集成逻辑。
