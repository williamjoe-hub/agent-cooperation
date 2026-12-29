"""Render the public cross-play panel with python -E -B build/chart7.py."""
import json
from pathlib import Path
from statistics import fmean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v6/build"))
from swarmfig import DOWN, FAMILIES, GRAY, INK, LINE, TITLES, UP, canvas, save, to_rgb

PARTNERS = ("rush", "team", "hold", "neural")
PAIRED = ("family", "policy", "env_seeds", "seeds0", "seeds1", "random_spawn", "swap_starts")


def read(name):
    return json.loads((ROOT / name).read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def index(zoo, earlier, families):
    indexed = {}
    for part, rows in enumerate((zoo, earlier)):
        for row in rows:
            if part == 0 and (row["split"] != "public" or row["partner"] == "self"):
                continue
            name, who, side = key = row["map"], row["partner"], row["role"]
            check(name in families and row["family"] == families[name], key)
            check(row["split"] == "public" and row["policy"] == "final", key)
            check(who in (PARTNERS[3:] if part else PARTNERS[:3]), key)
            check(side in (0, 1) and key not in indexed, key)
            check(all(len(row[a]) == len(set(row[a])) == 16
                      for a in ("env_seeds", "seeds0", "seeds1")), key)
            orders = row["orders"]
            check(len(orders) == 16 and all(type(x) is int and x >= 0 for x in orders), key)
            check(fmean(orders) == row["mean"], key)
            indexed[key] = row
    check(len(indexed) == len(TITLES) * len(PARTNERS) * 2, "Missing public rows")
    return indexed


def summarize(z6, l6, z7, n7):
    check(z6["maps"] == z7["maps"], "Mismatched layouts")
    public = [m for m in z6["maps"] if m["split"] == "public"]
    check(public == n7["maps"], "Neural partner layout mismatch")
    fam = {m["id"]: m["family"] for m in public}
    check(len(public) == len(fam) == 10 and set(fam) == set(TITLES), "Unexpected public layouts")
    check(set(fam.values()) == set(FAMILIES), "Incomplete family coverage")
    check(z6["simulator"] == z7["simulator"] == n7["simulator"], "Simulator mismatch")
    check(z7["archive"] == n7["archive"], "Different V7 ZIPs")
    check(z7["hashes"] == n7["hashes"], "V7 inputs changed")
    for key in ("evaluation", "neural", "external"):
        check(z6["hashes"][key] == z7["hashes"][key], "Evaluator or teammate changed")
    for k in ("agent", "evaluation", "neural"):
        check(l6["hashes"][k] == z6["hashes"][k], "V6 inputs changed")

    old = index(z6["rows"], l6["suites"]["heldout-current"], fam)
    new = index(z7["rows"], n7["rows"], fam)
    for key in old:
        check(all(old[key][k] == new[key][k] for k in PAIRED), f"Unpaired {key}")
    names = {f: [m for m in TITLES if fam[m] == f] for f in FAMILIES}
    data = {}
    for m in TITLES:
        before, after = [[fmean(rows[m, p, i]["mean"] for i in (0, 1))
                          for p in PARTNERS] for rows in (old, new)]
        diff = [b - a for a, b in zip(before, after)]
        # The earlier direct-action clone is reported separately from the three-network suite.
        data[m] = diff + [fmean(before[:3]), fmean(after[:3]), fmean(diff[:3])]
    total = [fmean(fmean(data[m][j] for m in group) for group in names.values())
             for j in range(7)]
    check(abs(total[5] - total[4] - total[6]) < 1e-10, "Incorrect weighted mean")
    return names, data, total


def signed(x):
    if abs(x) < 1e-10:
        return "0"
    return f"{x:+.3f}".replace("-", "−")


def draw(names, data, total, path):
    fig, text, line, box = canvas(71.8)
    xs = (44, 61, 78, 96, 114.7, 132.3, 153.8)
    text(0.5, 5.6, "类型", ha="left", bold=True)
    text(14.5, 5.6, "公开厨房", ha="left", bold=True)
    text(70, 2.9, "各学习型搭档的每局订单变化（V7 − V6）", bold=True)
    text(135.4, 2.9, "前三种搭档的每局平均订单", bold=True)
    line(35.5, 5.7, 104.6, 5.7)
    line(106.4, 5.7, 165, 5.7)
    for x, name in zip(xs, (*PARTNERS, "V6", "V7")):
        text(x, 8.3, name, INK if name == "V7" else GRAY, 9.6, bold=True, digits=True)
    text(xs[-1], 8.3, "变化", GRAY, 8.1)
    top, dy = 11.2, 4.83
    line(0, top, 165, top, INK, 0.72)
    maximum = max(abs(row[j]) for row in data.values() for j in range(4)) or 1

    def numbers(values, y, bottom=False):
        for j, (x, value) in enumerate(zip(xs, values)):
            if j in (4, 5):
                text(x, y, f"{value:.3f}", GRAY if j == 4 else INK, 9.4,
                     bold=bottom or j == 5, digits=True)
                continue
            pos, neg = value > 1e-10, value < -1e-10
            ink = UP if pos else DOWN if neg else GRAY
            if j < 4 and not bottom:
                bg = "#F3F6F6"
                if pos or neg:
                    strength = 0.08 + 0.29 * abs(value) / maximum
                    bg = tuple(1 - (1 - v) * strength for v in to_rgb(ink))
                    ink = "#00544D" if pos else "#873012"
                box(x - 8.2, y - dy / 2 + 0.22, 16.4, dy - 0.44, bg)
            text(x, y, signed(value), ink, 9.3, bold=bottom or pos or neg, digits=True)

    y = top
    for family, group in names.items():
        text(0.5, y + len(group) * dy / 2, FAMILIES[family], GRAY, 7.9, "left")
        for name in group:
            text(14.5, y + dy / 2, TITLES[name], INK, 8.2, "left")
            numbers(data[name], y + dy / 2)
            y += dy
        line(0, y, 165, y, LINE, 0.45)
    box(0, y, 165, 6.25, "#EAF5F3")
    line(0, y, 165, y, INK, 0.68)
    text(0.5, y + 3.12, "五类等权平均", INK, 8.4, "left", True)
    numbers(total, y + 3.12, bottom=True)
    text(0.5, 68.85, "每图每种搭档配对 32 局，两角色各 16 局。", GRAY, 7.7, "left")
    text(164.5, 68.85, "先在同类内平均各图，再对五类等权平均。", GRAY, 7.7, "right")
    path.parent.mkdir(parents=True, exist_ok=True)
    save(fig, path)


if __name__ == "__main__":
    tables = summarize(read("v6/logs/zoo-v6.json"), read("v6/logs/legacy6.json"),
                       read("logs/zoo7.json"), read("logs/neural7.json"))
    print(dict(zip((*PARTNERS, "V6", "V7", "delta"), tables[2])))
    draw(*tables, ROOT / "figures/cross7.pdf")
