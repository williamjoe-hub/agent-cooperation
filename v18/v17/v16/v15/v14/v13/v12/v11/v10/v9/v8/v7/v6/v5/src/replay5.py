"""Replay the exact heldout batch and capture state before actions, using frozen files."""

from pathlib import Path
import sys
import json

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT / "src"))
import heldout as h

log = h.LOG / "heldout-current.json"
data = h.read_json(log)
spec = data["maps"][8]
expect = [r for r in data["rows"] if r["map"] == spec["id"]]
assert spec["id"] == "known-handoff"
assert expect[1]["env_seeds"][1] == 97008001 and expect[1]["orders"][1] == 7
assert h.fingerprint(h.SRC) == data["sha256"]
assert h.TEMP == data["partner"]["temperature"] and h.NOISE == data["partner"]["noise"]
n = data["episodes_per_map_role"]
focus = n + 1
frames = []
history = [[] for _ in range(2 * n)]
metadata = []
endstate = []
orig_roll = h.ev.rollout


def capture(engine, rows):
    from dynamics import encode
    from core import kitchen

    original_reset, original_step = engine.reset, engine.step
    orig_make = h.ev.make_actor
    for r, recorded in zip(rows, expect, strict=True):
        assert all(recorded[k] == v for k, v in r.items())

    def make(row, side):
        actor = orig_make(row, side)
        if side != 1 or row["role"] != 1:
            return actor

        def act(ob):
            actions = actor(ob)
            ep = actor.__self__.sessions[1]
            resp = ep.response
            alt = resp.generic
            metadata.append(
                dict(
                    active=ep.active,
                    stalled=int(ep.stalled),
                    special=bool(resp.special),
                    style=int(alt.mode),
                    error=float(alt.error),
                    wait=int(alt.wait),
                    counts=list(resp.selections),
                    plan=len(alt.plan),
                    table=resp.table is not None,
                )
            )
            return actions

        return act

    def reset(case):
        nonlocal obs, k
        obs = original_reset(case)
        k = kitchen(obs[focus])
        assert len(obs) == 2 * n
        return obs

    def step(actions0, actions1):
        nonlocal obs
        nxt, rewards, blocked = original_step(actions0, actions1)
        frames.append(
            dict(
                obs=obs[focus],
                actions=[actions0[focus], actions1[focus]],
                orders=int(rewards[focus]),
                policy=metadata[-1],
            )
        )
        for j, ob in enumerate(obs):
            history[j].append(
                (encode(k, ob), actions0[j], actions1[j], int(rewards[j]))
            )
        obs = nxt
        return nxt, rewards, blocked

    obs = k = None
    engine.reset, engine.step = reset, step
    h.ev.make_actor = make
    orig_roll(engine, rows)
    for j, ob in enumerate(obs):
        history[j].append((encode(k, ob), None, None, None))
    endstate.append(obs[focus])
    return obs


h.ev.rollout = capture
_, actual = h.trial((8, spec, h.SRC, data["sha256"]))
assert len(frames) == len(metadata) == 400
assert all(a["orders"] == b["orders"] for a, b in zip(actual, expect, strict=True))
record = dict(
    spec=spec,
    original_sha256=h.ev.sha(log),
    input_sha256=data["sha256"],
    episode_index=1,
    role=1,
    rows=actual,
    frames=frames,
    batch=history,
    terminal=endstate[0],
)
out = h.LOG / "trace5.json"
out.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
print("Full batch equals 32 recorded order totals. Replay SHA256:", h.ev.sha(out))
