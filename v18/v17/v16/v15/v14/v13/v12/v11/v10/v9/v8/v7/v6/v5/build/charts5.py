"""Policy comparisons for the V5 report. Run python build/charts5.py.

Use full 16-episode logs from both releases. The common pairing routines
in swarmfig.py check grids, seeds and seats before any aggregation.
"""

import argparse
import math
from pathlib import Path

from matplotlib.colors import to_rgb
from swarmfig import (
    DOWN,
    FAMILIES,
    GRAY,
    INK,
    ROOT,
    SEEDS,
    TITLES,
    UP,
    canvas,
    paired,
    save,
)


def signed(value):
    """Never print a rounded negative zero, including in small test inputs."""
    if not value:
        return "0.00"
    if abs(value) < 0.005:
        return ("+" if value > 0 else "−") + "<0.01"
    return f"{value:+.2f}".replace("-", "−")


def span(values):
    """Smallest symmetric range, rounded up to a readable two-digit tick."""
    peak = max(map(abs, values))
    if not math.isfinite(peak):
        raise ValueError("Non-finite change")
    if not peak:
        return 0
    quantum = max(0.01, 10 ** (math.floor(math.log10(peak)) - 1))
    return math.ceil(peak / quantum - 1e-10) * quantum


def public(data, folder):
    assert set(data) == set(TITLES)
    fig, t, line, box = canvas(78)
    t(0.8, 5.7, "公开厨房", ha="left", bold=True)
    line(0, 10, 165, 10, INK, 0.7)
    for i, (name, label) in enumerate(TITLES.items()):
        y = 13.35 + i * 6.7
        t(0.8, y, label, ha="left", size=8.0)
        line(0, y + 3.35, 165, y + 3.35)
    for j, title in enumerate(("自协作", "交叉协作")):
        x = 22 + j * 72
        unit = span(r[j][2] for r in data.values())
        mid = x + 41.85
        radius = 12.7
        t(x + 13.0, 2.6, title, bold=True, size=8.1)
        t(x + 10.55, 7.2, "V4", GRAY, 8.5, "right", digits=True)
        t(x + 13.0, 7.2, "→", GRAY, 7.0)
        t(x + 15.5, 7.2, "V5", INK, 8.5, "left", True, True)
        t(mid, 2.6, "每局订单变化", GRAY, 7.5)
        t(x + 69.3, 5.3, "差值", INK, 7.6, "right", True)
        if unit:
            for edge in (-1, 1):
                t(
                    mid + edge * radius,
                    7.2,
                    signed(edge * unit),
                    GRAY,
                    7.7,
                    ha="right" if edge > 0 else "left",
                    digits=True,
                )
            t(mid, 7.2, "0", GRAY, 7.7, digits=True)
        else:
            t(mid, 7.2, "全部持平", GRAY, 7.3)
        line(mid, 10, mid, 77, "#98B1B6", 0.55)
        if j:
            line(x - 1, 1, x - 1, 77)
        for i, name in enumerate(TITLES):
            y = 13.35 + i * 6.7
            a, b, value = data[name][j]
            t(x + 10.55, y, f"{a:.2f}", GRAY, 9.1, "right", digits=True)
            t(x + 13.0, y, "→", GRAY, 7.0)
            t(x + 25.5, y, f"{b:.2f}", INK, 9.1, "right", True, True)
            color = UP if value > 0 else DOWN if value < 0 else GRAY
            if value:
                width = radius * abs(value) / unit
                box(mid if value > 0 else mid - width, y - 1.25, width, 2.5, color)
            else:
                box(mid - 0.35, y - 0.35, 0.7, 0.7, "#99AEB2")
            t(
                x + 69.3,
                y,
                signed(value),
                color,
                8.8,
                "right",
                bool(value),
                True,
            )
    save(fig, folder / "public5.pdf")


def transfer(data, folder):
    expected = {(family, seed) for family in FAMILIES for seed in SEEDS}
    assert set(data) == expected
    fig, t, line, box = canvas(74)
    t(0.8, 5.4, "地图类别", ha="left", bold=True)
    t(22, 5.4, "协作", bold=True)
    line(0, 10, 165, 10, INK, 0.7)
    values = [row[2] for pair in data.values() for row in pair]
    ceiling = max(map(abs, values)) or 1
    worst = min(values)
    for i, seed in enumerate(SEEDS):
        x = 29 + i * 13.6
        t(x + 6.8, 5.4, str(seed), INK, 9.2, bold=True, digits=True)
        if i in (2, 4):
            line(x, 1, x, 69, c="#94B1B0")
    for g, (family, title) in enumerate(FAMILIES.items()):
        y = 10.25 + g * 11.7
        t(0.8, y + 5.85, title, ha="left", bold=True)
        line(0, y + 11.7, 165, y + 11.7)
        for j, task in enumerate(("自协作", "交叉")):
            yy = y + j * 5.85
            t(22, yy + 2.925, task, GRAY, 7.6)
            for i, seed in enumerate(SEEDS):
                x = 29 + i * 13.6
                d = data[family, seed][j][2]
                if d == 0:
                    box(x + 0.28, yy + 0.25, 13.04, 5.35, "#F4F7F7")
                    t(x + 6.8, yy + 2.925, "0", GRAY, 8.3, digits=True)
                    continue
                k = 0.075 + 0.365 * abs(d) / ceiling
                color = UP if d > 0 else DOWN
                bg = tuple(1 - (1 - v) * k for v in to_rgb(color))
                highlight = DOWN if d == worst and d < 0 else "none"
                box(x + 0.28, yy + 0.25, 13.04, 5.35, bg, highlight, 0.85)
                t(
                    x + 6.8,
                    yy + 2.925,
                    signed(d),
                    "#004D47" if d > 0 else "#842F11",
                    8.6,
                    bold=True,
                    digits=True,
                )
    t(
        0.8,
        71.65,
        "各列为地图生成种子。单元格表示 V5 减去 V4 的每局订单数。",
        GRAY,
        7.2,
        "left",
    )
    if worst < 0:
        t(164.5, 71.65, "方框标出最大降幅", DOWN, 7.2, "right")
    else:
        t(164.5, 71.65, "各项均无下降", UP, 7.2, "right")
    save(fig, folder / "transfer5.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "v4/logs")
    parser.add_argument("--current", type=Path, default=ROOT / "logs")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument("--public-only", action="store_true")
    args = parser.parse_args()
    suites = ["final"] if args.public_only else ["final", "fresh", "extra"]
    known, generated = paired(args.baseline, args.current, suites)
    args.output.mkdir(parents=True, exist_ok=True)
    public(known, args.output)
    if not args.public_only:
        transfer(generated, args.output)
