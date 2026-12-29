# Lab 4 协作智能体 V9-R

正式 OJ 推荐文件为 `revised/oj.zip`，大小 9,072,115 字节，共 34 个根目录文件。SHA-256 为 `d5bcfc181de4c1616f8074260eec0b088ad43a620e91621b7763aa779e696a3b`。根目录的 `oj.zip` 是初版 V9，`base/oj.zip` 是 V8-R。三份推理包分别独立。复现包中以源码和冻结权重保存，解压后运行下文的重建命令即可得到三份文件。


## 结果

| 搭档池 | V8-R 综合 | V9 综合 | V9-R 综合 | V9-R 较 V8-R | 综合差值 95% 区间 | 公开交叉变化 | 新图交叉变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 最后终验 | 11.6063 | 11.6071 | 11.6682 | +0.0619 | +0.0256 至 +0.0988 | +0.1372 | +0.0219 |
| 首轮诊断 | 12.3409 | 12.3545 | 12.4010 | +0.0600 | +0.0251 至 +0.0958 | +0.1167 | +0.0703 |
| 原有开发 | 12.2109 | 12.2629 | 12.3366 | +0.1257 | +0.0981 至 +0.1533 | +0.2729 | +0.0609 |

每套 20 张图、120 个条件、每条件 16 局，每局 400 步。公开自协作、交叉协作、迁移的权重为 2/7、3/7、2/7。五类地形等权，迁移项内的自协作与交叉各半。配对重采样 4,000 次，图内不同角色、搭档和版本共享一组起点下标。区间只衡量固定地图与搭档下的局间波动。最终一套新图交叉的区间为 −0.017 至 +0.056，仍有不确定性。

- 终验组 porter、weave、spark 用 48 万条另行生成的示范训练。新图种子 8640713、8640714。三种网络在公开图上均有提升，生成图中 weave 小幅回落。冻结方案后只用这一批作最终独立检验。
- 首轮组 cargo、coop、drift 用另外 48 万条示范训练。新图种子 9493361、9493362。这批用于 V9 初次验证，之后已参与诊断。开发组 quick、shared、direct 沿用 V8-R，生成图种子 757370、757371。
- 三套的生成图均各使用其中后两种搭档。V8-R 与初版 V9 从本地 ZIP 载入，开发组的 V8-R 对照直接取自 `v8/logs/src-repeat.json`。V9-R 仅对公开单锅及已知多房间图启用新改动。每套从 V9-R 解压目录重测这两图、14 个条件、224 局。其余 1,696 局按几何条件、原始文件、图面与种子检查后沿用 V9。没有按得分择优拼接。
- 另用紧凑模拟器、30 张新图和五种开发网络测试 240 对交叉协作，8.492 提升至 8.592。开阔图六张全部提高，多房间图净少 11 单。该项没有自协作，不计入综合。
- `revised/logs/verify.json` 核对 V9-R 的 6 张图、双角色、源码和 ZIP，含重置、动作范围、批量与单局一致性。另从终验组抽取七个条件，在一个逻辑核重放 112 局，逐局交付数吻合。最大单批 0.642 秒，最大条件累计 17.855 秒，工作集峰值 198.93 MiB。常规并行测量、单核重放均未发现超时。硬件及负载差异仍可能影响用时。

## 复现

本地使用 Windows、Python 3.11.15、NumPy 2.2.6 和 JAX 0.6.2。推理仅依赖 NumPy、Python 标准库和提交包内文件。建议解压到较短的路径，在根目录执行。

```text
python -m pip install -r v8/v7/v6/requirements-local.txt
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
python -E -B build/rebuild9.py
python -E -B build/scores9.py
python -E -B build/extra9/scores9.py
python -E -B build/final9.py
python -E -B build/stress9/check.py --summary
python -E -B build/replay9/check.py
```

从零运行评估时请在副本中执行，重新计时会覆盖日志。若机器内存有限，可调低 workers。两份 pinned 脚本使用 Windows 进程亲和性。

```text
python -E -B build/run9.py base blind --workers 4
python -E -B build/run9.py src blind --workers 6
python -E -B build/run9.py src prior --workers 5
python -E -B build/extra9/run9.py base extra --workers 6
python -E -B build/extra9/run9.py src extra --workers 7
python -E -B build/scores9.py
python -E -B build/extra9/scores9.py
python -E -B build/recheck9.py
python -E -B build/final9.py
python -E -B src/verify.py
python -E -B revised/src/verify.py
python -E -B build/pinned9.py
python -E -B build/extra9/pinnedR.py
python -E -B build/stress9/check.py
python -E -B build/replay9/replay9.py
```

## 代码和日志

- 冻结策略和训练沿革见 `v8/README.md`、`v8/v7/README.md` 以及更早的训练目录。早期联合搜索训练另需 C++17。V9 沿用 V8-R 的策略权重。可在副本执行 `python -E -B build/lab9.py` 和 `python -E -B build/extra9/labextra.py` 重新训练本地评估网络，随后需要重跑对应评测以更新摘要。
- `build/integrate9.py` 从 V8-R 合入隔墙补锅、环图任务规划、开阔图意图预测、复杂图短时接手和收官路线。开发分支和日志在 lane9、pair9、motion9 以及 pilot、end、idle、deal、pool、spacious、close、close2。各轮原始参数保存在对应 JSON 中。dual.json 为镜像路线试验。pairplus 的动态回退没有入选。
- `build/revise9.py` 生成推荐版本。单锅图增加烹饪期的协作控制，开发对照为 `python -E -B build/little9.py confirmone --maps 0 --names cargo early quick shared neural drift team coop rush direct plain flex --modes 0 1 12 --n 9 --seed 531723 --workers 7`。多房间图的隔墙暂存规则、开发与复核在 `build/more9/`。完整评测以 `revised/summary.json` 为准。
- `compare.html` 为 V8-R 与初版 V9 的两局离线回放，展示提升和退步各一例。所用两张图不在 V9-R 的修改范围内。
