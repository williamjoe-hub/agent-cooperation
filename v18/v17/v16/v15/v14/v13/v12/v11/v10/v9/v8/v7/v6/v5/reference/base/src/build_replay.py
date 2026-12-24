"""Build the standalone offline replay from the frozen Agent and evaluation logs."""

import json
from pathlib import Path

from evaluate import HORIZON, LOG, ROOT, read_json, rollout, sha
from arena.engine import Engine
from policy_lib import DIRS


def scene(trace):
    row, k = trace["row"], trace["episode"]
    states = [f["obs"] for f in trace["frames"]] + [trace["terminal"]]
    assert len(states) == HORIZON + 1
    grid = trace["spec"]["grid"]
    pots = [(x, y) for y, line in enumerate(grid) for x, cell in enumerate(line) if cell == "P"]
    frames, count = [], 0
    for t, state in enumerate(states):
        assert state["step"] == t
        turn = trace["frames"][t] if t < HORIZON else {"actions": [None, None], "orders": 0}
        players = []
        for side, p in enumerate(state["players"]):
            x, y = p["position"]
            a = turn["actions"][side]
            blocked = False
            if a is not None and a < 4:
                dx, dy = DIRS[a]
                # Turning to face a counter is intentional. Only count failed
                # movement to an actual walkable cell as an obstruction.
                blocked = (not state["walls"][y + dy][x + dx] and
                           p["position"] == states[t + 1]["players"][side]["position"])
            players.append(dict(x=x, y=y, dir=p["direction"], item=p["inventory"], a=a, block=blocked))
        loose = [[x, y, obj] for y, line in enumerate(state["objects"])
                 for x, obj in enumerate(line) if obj in (3, 5, 9)]
        frames.append(dict(p=players, loose=loose, pots=[state["pot_timers"][y][x] for x, y in pots],
                           orders=count, gain=turn["orders"]))
        count += turn["orders"]
    assert count == row["orders"][k]
    deliveries = [i for i, f in enumerate(frames) if f["gain"]]
    blocks = []
    for i, f in enumerate(frames):
        if any(p["block"] for p in f["p"]):
            if blocks and blocks[-1][1] == i - 1:
                blocks[-1][1] = i
            else:
                blocks.append([i, i])
    print(row["map"], k, count, "orders at", deliveries, "blocks:", blocks)
    return dict(name=row["map"], episode=k, seed=row["env_seeds"][k], option=row["option"],
                roles=["本组策略" if row["role"] in (-1, i) else row["partner"] for i in (0, 1)],
                grid=grid, pots=pots, total=count, mean=row["mean"], n=len(row["orders"]),
                frames=frames, deliveries=deliveries, blocks=blocks)


def main():
    final = read_json(LOG / "final.json")
    for file, digest in final["sha256"].items():
        if sha(ROOT / file) != digest:
            raise RuntimeError(f"{file} differs from the evaluated snapshot.")
    original = next(r for r in final["rows"] if r["map"] == "coord_ring" and r["partner"] == "self")
    row = dict(original)
    spec = next(m for m in final["maps"] if m["id"] == row["map"])
    trace = rollout(Engine(spec), [row], trace_index=0)
    assert row["orders"] == original["orders"], "Self-play rerun changed"
    failure = read_json(LOG / "failure.json")
    assert failure["spec"] in final["maps"]
    assert any(all(r[k] == failure["row"][k] for k in
                   ("map", "partner", "role", "env_seeds", "orders", "option")) for r in final["rows"])
    scenes = [scene(dict(row=row, spec=spec, episode=0, **trace)), scene(failure)]
    payload = json.dumps(scenes, separators=(",", ":"), ensure_ascii=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("replay.template.html").read_text(encoding="utf-8")
    assert template.count("/*SCENES*/") == 1
    (ROOT / "replay.html").write_text(template.replace("/*SCENES*/", payload), encoding="utf-8")


if __name__ == "__main__":
    main()
