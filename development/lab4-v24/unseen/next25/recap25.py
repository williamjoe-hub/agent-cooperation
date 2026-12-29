"""Check consistency of all frozen reports and render a concise four-controller table."""

from pathlib import Path
from collections import Counter
import hashlib, json

D = Path(__file__).resolve().parent
root = D / "final25"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(name):
    return json.loads((root / f"{name}.json").read_bytes())


def key(r):
    return r["j"], r["pool"], r["role"], r["episode"]


def fmt(v):
    return f"{v:+.3f}"


groups = ("rule", "test", "combined")
labels = {
    "rule": "规则",
    "test": "行为克隆",
    "combined": "合计",
    "open": "开阔",
    "ring": "环形",
    "bottleneck": "瓶颈",
    "multiroom": "多房间",
    "v22": "V22-S",
    "anchor25": "收尾",
    "united24": "陌生图响应",
    "aisle25": "通道避让",
}


def main():
    config = read("protocol")
    sums = read("verification")
    assert (
        digest(root / "protocol.json")
        == "6c9b050398735984678bf552d3118e7af4d52049f07413c94ea1c1de302beb76"
    )
    for f, h in config["versions"].items():
        assert digest(D / f) == h
    assert config["maps"] == list(range(96, 128)) and config["pools"] == [
        "rule",
        "test",
    ]
    names = config["controllers"]
    scores = {n: {} for n in names}
    reports = {}
    for x, a in enumerate(names):
        assert sums[a]["frames"] == 102400 and sums[a]["episodes"] == 256
        for b in names[x + 1 :]:
            merged = {}
            for group in groups:
                data = read(f"{a}-{b}-{group}")
                reports[a, b, group] = data
                assert data["baseline"] == a and data["variant"] == b
                assert len(data["rows"]) == (256 if group == "combined" else 128)
                assert data["total"]["maps"] == 32
                table = {key(r): r for r in data["rows"]}
                if group == "combined":
                    assert merged == table
                else:
                    merged.update(table)
                assert data["total"]["orders"] == [
                    sum(row[f] for row in data["rows"]) for f in ("base", "score")
                ]
                for row in data["rows"]:
                    for side, field in ((a, "base"), (b, "score")):
                        old = scores[side].setdefault(key(row), row[field])
                        assert old == row[field]
    for n in names:
        assert sum(scores[n].values()) == sums[n]["orders"]
    text = [
        "# 最终独立四组比较",
        "",
        "保留图 j96–127，覆盖四种布局，每图配一个规则搭档和一个未用于调参的 BC 搭档。每组搭档 128 局，共 256 局，每局 400 步。各列按相同地图、搭档、角色、初态和种子配对。四组均沿用 V22-S 开局。增加模块的顺序依次是团队收尾、陌生图响应和通道避让。",
        "",
        "|搭档|图数|局数|V22-S|收尾|陌生图响应|通道避让|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        values = [
            sum(v for k, v in scores[n].items() if g == "combined" or k[1] == g)
            for n in names
        ]
        text.append(
            f"|{labels[g]}|32|{256 if g == 'combined' else 128}|"
            + "|".join(map(str, values))
            + "|"
        )
        print(g, values)
    text += [
        "",
        "## 成对变化",
        "",
        "胜平负按单局实际交餐数比较。均值的 95% 区间按 32 张地图重采样 5,000 次，固定随机种子 249708。去掉任意一张图后的区间取 32 个对应均值的最小值与最大值。",
        "",
        "|基线|候选|搭档|总增量|局均增量|95% 区间|胜／平／负|去一图增量范围|",
        "|---|---|---|---:|---:|---|---|---|",
    ]
    pairs = [
        ("v22", "aisle25"),
        ("anchor25", "aisle25"),
        ("anchor25", "united24"),
        ("united24", "aisle25"),
    ]
    for a, b in pairs:
        for g in groups:
            data = reports[a, b, g]
            total = data["total"]
            delta = total["orders"][1] - total["orders"][0]
            lo, hi = total["confidence95"]
            wdl = "／".join(map(str, total["win_draw_loss"]))
            by = Counter()
            for r in data["rows"]:
                by[r["j"]] += r["score"] - r["base"]
            rest = [
                (delta - gap) / (total["episodes"] * 31 / 32) for gap in by.values()
            ]
            assert len(rest) == 32
            text.append(
                f"|{labels[a]}|{labels[b]}|{labels[g]}|{delta:+d}|{fmt(total['delta'])}|[{fmt(lo)}, {fmt(hi)}]|{wdl}|[{fmt(min(rest))}, {fmt(max(rest))}]|"
            )
            print(a, b, g, delta, fmt(total["delta"]), fmt(lo), fmt(hi), wdl)
    text += [
        "",
        "## 地形分组",
        "",
        "每一地形仅 8 张地图。下表用于说明增益分布，不能从某一类型单独推断其他地图上的效果。",
        "",
        "|搭档|地形|V22-S|收尾|陌生图响应|通道避让|通道避让相对 V22-S|通道避让相对陌生图响应|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        for fam in ("open", "ring", "bottleneck", "multiroom"):
            a, b = reports["v22", "anchor25", g]["groups"]["family"][fam]["orders"]
            c, d = reports["united24", "aisle25", g]["groups"]["family"][fam]["orders"]
            text.append(
                f"|{labels[g]}|{labels[fam]}|{a}|{b}|{c}|{d}|{d - a:+d}|{d - c:+d}|"
            )
            print(g, fam, a, b, c, d)
    text += [
        "",
        "四组累计 409,600 帧。verification.json 记录了回放校验计数。protocol.json 列明基线与各组件的 SHA-256 值，recap25.py 复核其中标记的程序版本、全部 18 份统计结果间的逐局一致性及汇总订单数。单出口洋葱站专项、普通分工几何专项和每图独立训练的补充弱搭档均另行记录。",
    ]
    (root / "RESULTS.md").write_text("\n".join(text) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
