"""Build the standalone offline replay from the frozen Agent and evaluation logs."""

import json
from pathlib import Path

from evaluate import HORIZON, LOG, ROOT, read_json, sha
from benchmark import run_rows
from policy_lib import DIRS


def spans(flags):
    """Inclusive zero-based intervals of consecutive flagged decisions."""
    windows = []
    for i, active in enumerate(flags):
        if active:
            if windows and windows[-1][1] == i - 1:
                windows[-1][1] = i
            else:
                windows.append([i, i])
    return windows


def scene(trace):
    row, k = trace["row"], trace["episode"]
    states = [f["obs"] for f in trace["frames"]] + [trace["terminal"]]
    assert len(states) == HORIZON + 1
    grid = trace["spec"]["grid"]
    pots = [
        (x, y)
        for y, line in enumerate(grid)
        for x, cell in enumerate(line)
        if cell == "P"
    ]
    frames, count = [], 0
    for t, state in enumerate(states):
        assert state["step"] == t
        turn = (
            trace["frames"][t]
            if t < HORIZON
            else {"actions": [None, None], "orders": 0}
        )
        players = []
        for side, p in enumerate(state["players"]):
            x, y = p["position"]
            a = turn["actions"][side]
            blocked = False
            if a is not None and a < 4:
                dx, dy = DIRS[a]
                # Turning to face a counter is intentional. Only count failed
                # movement to an actual walkable cell as an obstruction.
                blocked = (
                    not state["walls"][y + dy][x + dx]
                    and p["position"] == states[t + 1]["players"][side]["position"]
                )
            players.append(
                dict(
                    x=x,
                    y=y,
                    dir=p["direction"],
                    item=p["inventory"],
                    a=a,
                    block=blocked,
                )
            )
        loose = [
            [x, y, obj]
            for y, line in enumerate(state["objects"])
            for x, obj in enumerate(line)
            if obj in (3, 5, 9)
        ]
        frames.append(
            dict(
                p=players,
                loose=loose,
                pots=[state["pot_timers"][y][x] for x, y in pots],
                orders=count,
                gain=turn["orders"],
            )
        )
        count += turn["orders"]
    assert count == row["orders"][k]
    deliveries = [i for i, f in enumerate(frames) if f["gain"]]
    decisions = frames[:-1]
    blocks = spans(any(p["block"] for p in f["p"]) for f in decisions)
    gaps = spans(not f["gain"] for f in decisions)
    # Count a ready pot only while it remains ready after the action.
    # The collecting interaction itself does not add an idle step.
    waits = sorted(
        [a, b, j]
        for j in range(len(pots))
        for a, b in spans(
            f["pots"][j] == nxt["pots"][j] == 0 for f, nxt in zip(decisions, frames[1:])
        )
    )

    def longest(data):
        return max(data, key=lambda s: s[1] - s[0], default=None)

    print(
        row["map"],
        row["partner"],
        k,
        count,
        "orders at",
        deliveries,
        "longest blockage",
        longest(blocks),
        "longest ready pot",
        longest(waits),
        "longest delivery gap",
        longest(gaps),
    )
    return dict(
        name=row["map"],
        episode=k,
        seed=row["env_seeds"][k],
        partner=row["partner"],
        roles=[
            "本组策略" if row["role"] in (-1, i) else row["partner"] for i in (0, 1)
        ],
        grid=grid,
        pots=pots,
        total=count,
        mean=row["mean"],
        n=len(row["orders"]),
        frames=frames,
        deliveries=deliveries,
        blocks=blocks,
        waits=waits,
        gap=longest(gaps),
    )


def main():
    final = read_json(LOG / "final.json")
    for file, digest in final["sha256"].items():
        if sha(ROOT / file) != digest:
            raise RuntimeError(f"{file} differs from the evaluated snapshot.")
    failure = read_json(LOG / "failure.json")
    spec, episode, worst = failure["spec"], failure["episode"], failure["row"]
    assert spec in final["maps"] and spec["id"] == worst["map"]
    same_map = [r for r in final["rows"] if r["map"] == spec["id"]]
    assert any(
        all(
            r[k] == worst[k]
            for k in (
                "partner",
                "role",
                "env_seeds",
                "seeds0",
                "seeds1",
                "random_spawn",
                "swap_starts",
                "orders",
                "mean",
            )
        )
        for r in same_map
    )
    # Pair by identical initialization, including the parity of swapped starts.
    reference = next(r for r in same_map if r["partner"] == "self")
    if worst["partner"] == "self":
        reference = min(
            (r for r in same_map if r["partner"] != "self"), key=lambda r: r["mean"]
        )
    assert all(
        reference[key] == worst[key]
        for key in ("env_seeds", "swap_starts", "random_spawn")
    )
    row = dict(reference)
    trace = run_rows(spec, [row], trace=episode)
    assert row["orders"] == reference["orders"], "Comparison replay changed"
    assert trace["frames"][0]["obs"] == failure["frames"][0]["obs"]
    other = dict(row=row, spec=spec, episode=episode, **trace)
    ordered = (other, failure) if reference["partner"] == "self" else (failure, other)
    scenes = [dict(scene(t), weakest=t is failure) for t in ordered]
    payload = json.dumps(scenes, separators=(",", ":"), ensure_ascii=False).replace(
        "<", r"\u003c"
    )
    template = (
        Path(__file__).with_name("replay.template.html").read_text(encoding="utf-8")
    )
    assert template.count("/*SCENES*/") == 1
    (ROOT / "replay.html").write_text(
        template.replace("/*SCENES*/", payload), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
