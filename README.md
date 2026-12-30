# 双人厨房协作 · V30 Cove

[下载 Cove 原包](https://github.com/williamjoe-hub/agent-cooperation/raw/refs/heads/main/oj.zip) · [推理入口](src/submission.py) · [开发和复现](CONTRIBUTING.md) · [逐局记录](logs)

当前候选版 **V30 Cove** 的 [oj.zip](oj.zip) 共 120,992,512 字节，[src/](src) 与包内 358 个文件逐一对应。见 [校验值](SHA256SUMS) 和 [构建清单](package.json)。尚未确认正式 OJ 成绩。

[构建脚本](development/lab4-v30/build/make30.py) · [Cove 本地对照记录](development/lab4-v30/logs) · [V29 Islet](development/islet) · [V28 Gale](development/gale)

```text
a02b2b9ab6a577def3806062236effde9e47fe3b093defdda1128acb1f27e9af
```

## 获取和核对

`oj.zip` 使用 Git LFS。只想拿提交包时，用上面的原包下载链接。若下载的文件只有百余字节，说明拿到的是 LFS 指针。克隆仓库后可执行以下命令，或从 [源码重建](CONTRIBUTING.md)。

```sh
git lfs install
git clone https://github.com/williamjoe-hub/agent-cooperation.git
cd agent-cooperation
git lfs pull
python -E -B tools/release.py
```

## V28 历史配对成绩

每套包含 20 张地图、120 个条件，每个条件 16 局。比较使用相同的地图、队友、角色和随机种子。两套结果均来自本地，**Gale 的正式 OJ 成绩待回传**。

| 测试集 | 版本 | 综合 | 已知图自协作 | 已知图陌生队友 | 新图迁移 |
| --- | --- | ---: | ---: | ---: | ---: |
| Harbor | [Gale](logs/gale-harbor.json) | **12.9751** | 15.1167 | 12.3135 | 11.8258 |
| Harbor | [Iris](logs/iris-harbor.json) | 12.9298 | 15.1167 | 12.2267 | 11.7977 |
| Opal | [Gale](logs/gale-opal.json) | **12.9623** | 15.1042 | 12.2472 | 11.8930 |
| Opal | [Iris](logs/iris-opal.json) | 12.9370 | 15.1042 | 12.2278 | 11.8336 |

相比 Iris，Gale 在 [Harbor](logs/gale-harbor-vs-iris.json) 和 [Opal](logs/gale-opal-vs-iris.json) 的综合分分别提高 0.0452 和 0.0253。分项中，Opal 已知图的学习型队友协作下降 0.0563，新图的学习型队友协作提高 0.2375。用 `python -E -B tools/check_scores.py` 可直接从已有记录复算表中各项，无需运行对局。

## 从哪里开始改

| 目标 | 相关文件 |
| --- | --- |
| 看一次决策如何产生 | [主入口](src/submission.py) · [队友路由](src/router27.py) · [响应选择](src/adapter28.py) |
| 调整地图适配与路径分工 | [路线代价](src/paths27.py) · [策略切换](src/tides27.py) · [导航策略](src/pilot28.py) |
| 检查发布过程 | [Gale 组装脚本](development/lab4-v27/build/publish28.py) · [模型与配置](development/lab4-v27/build/act) · [文件清单](package.json) |
| 找到旧版本 | [V20-R 至 V27](development/versions.json) · [V19 和更早的版本](v19) · [早期历史](history) |
| 查看旧版网页回放 | 下载 [V19 回放](v19/replay.html) 后离线打开，或查看 [JavaScript](v19/viewer.js)。回放内容为历史对局。 |

起始代码与第三方说明见 [starter](starter)、[NOTICE](NOTICE.txt) 和 [JaxMARL 许可](THIRD_PARTY_LICENSE_JAXMARL.txt)。
