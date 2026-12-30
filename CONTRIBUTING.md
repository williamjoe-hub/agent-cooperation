# 协作与复现

在仓库根目录运行命令。打包、逐文件校验和成绩复算只用 Python 标准库。这里用 Windows 下的 CPython 3.11.15 验证，开发组装额外使用 NumPy 2.2.6。课程提供的环境定义保存在 [environment.yml](environment.yml)。

## 拿到原包或从源码重建

已有 Git LFS 原包时，第一条命令会核对 ZIP 哈希、成员清单、每个文件的 SHA-256 和 Python 语法。第二条从 [src](src) 重建并执行同样的检查。输出路径必须是新文件。

```sh
python -E -B tools/release.py
python -E -B tools/release.py --rebuild dist/oj.zip
```

不同的 zlib 版本可能导致压缩字节有差异。如果脚本提示文件一致但编码不同，直接使用 [原包](https://github.com/williamjoe-hub/agent-cooperation/raw/refs/heads/main/oj.zip)。提交前核对 [SHA256SUMS](SHA256SUMS)。

根目录默认校验 V30 Palma。重建历史版本时可加 --baseline islet 或 --baseline gale。下文的成绩复算和组装检查针对 V28。

## 复核 Gale 的生成过程

[版本清单](development/versions.json) 保存 V20-R、V21-R、V22、V23-R、V24、V25、V26、V27 的原包哈希和 ZIP 元数据。每个版本目录下有冻结的 `src` 和 `files.json`。本次基线为 V26 Summit，对照为 V27 Iris。Gale 的新代码和权重保留在 [lab4-v27/build](development/lab4-v27/build)，从 [publish28.py](development/lab4-v27/build/publish28.py) 的 `GALE` 配置开始查看。

```sh
python -E -B tools/release.py --baseline lab4-v26 --rebuild development/lab4-v26/oj.zip
python -E -B tools/check_build.py
```

若 V26 原包已经存在，可省略第一条。第二条在内存中用实际发布逻辑装配 58 个新增或改动的文件，核对全部 331 个成员和变更清单。要取回 Iris，可用 `python -E -B tools/release.py --baseline lab4-v27 --rebuild dist/iris.zip`。

## 检查本地比较

运行 `python -E -B tools/check_scores.py`。它读取 [logs](logs) 中的逐局订单，检查每个版本的原包哈希、队友权重、地图、角色和种子，复算并核对六组成绩。每张地图先分别平均自协作和交叉协作结果，再对类别内地图与五种类别依次等权平均。新图自协作与交叉协作各占一半。综合分按已知图自协作、已知图交叉协作、新图迁移分别加权 2/7、3/7、2/7。

[Harbor 配置](logs/harbor-locked.json) 和 [Opal 配置](logs/opal-locked.json) 对应的学习型队友权重在 [partners](development/lab4-v26/build/partners)。[评测脚本](development/lab4-v27/build/tournament27.py) 和 [配对分析](development/lab4-v27/build/compare27.py) 保留原实验时的目录约定。历史训练脚本可能依赖本地编译器、额外生成的中间文件和路径。仓库包含推理、打包和复核所用的权重及记录，未收录每一步训练缓存、本机编译产物、未完成的候选和课程报告。

## 开发新分支

先从 `main` 切出自己的分支。修改 `src` 后使用独立文件名，避免覆盖验证过的原包。

```sh
git switch -c experiment/my-policy
python -E -B tools/release.py --custom dist/my-policy.zip
```

`--custom` 只检查新包与当前源码是否相符，不能继承 Gale 的实测结果。合并改动前请附测试条件和对照记录。旧版 HTML、JavaScript 和开发说明位于 [v19](v19/CONTRIBUTING.md)，旧版命令在 `v19` 目录中执行。
