"""Re-run both sides of the frozen submission. Usage: python src/verify.py"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile


SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
MAPS = ("cramped_room", "known-multiroom", "forced_coord", "counter_circuit", "known-bottleneck", "known-handoff")
N, STEPS = 16, 400
ENV = list(range(5400, 5400 + N))
SEEDS = list(range(5500, 5500 + N))
PARTNER = list(range(5600, 5600 + N))


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def deliveries(obs, actions, dirs):
    """Count serving interactions from the pre-step state, independent of reward."""
    count = 0
    for player, act in zip(obs["players"], actions):
        if act == 5 and player["inventory"] == 9:
            x, y = player["position"]
            dx, dy = dirs[player["direction"]]
            count += obs["objects"][y + dy][x + dx] == 7
    return count


def worker(artifact, output):
    # The child starts in isolated mode. Load the policy before adding simulator
    # sources so the archive cannot accidentally resolve a local helper module.
    sys.path.insert(0, str(artifact))
    tic = perf_counter()
    import submission
    import_time = perf_counter() - tic
    check(Path(submission.__file__).resolve() == artifact / "submission.py", "wrong import")
    sys.path.insert(1, str(SRC))
    import numpy as np
    from arena.engine import Engine
    from policy_lib import DIRS, greedy
    # Keep only the submitted directory on the path for lazy policy imports.
    sys.path.pop(1)

    specs = {s["id"]: s for s in json.loads((ROOT / "public-maps.json").read_bytes())}
    results = []
    for name in MAPS:
        spec = specs[name]
        engine = Engine(spec)
        case = dict(env_seeds=ENV, random_spawn=spec["source"] == "generated", swap_starts=True)
        for role in (0, 1):
            obs = engine.reset(case)
            rng = [np.random.default_rng(s) for s in PARTNER]
            tic = perf_counter()
            agent = submission.Agent(str(artifact))
            agent.reset(SEEDS.copy(), role)
            init = perf_counter() - tic
            times, history = [], []
            trace = hashlib.sha256()
            totals = np.zeros(N)
            for step in range(STEPS):
                where = f"{name} role={role} step={step}"
                tic = perf_counter()
                ours = agent.act_batch(obs)
                times.append(perf_counter() - tic)
                check(type(ours) is list and len(ours) == N and
                      all(type(a) is int and 0 <= a <= 5 for a in ours), f"action: {where}")
                history.append((obs, ours.copy()))
                other = [greedy(o, 1 - role, r, "balanced") for o, r in zip(obs, rng)]
                a0, a1 = (other, ours) if role else (ours, other)
                trace.update(bytes(a0 + a1))
                counts = [deliveries(o, pair, DIRS) for o, pair in zip(obs, zip(a0, a1))]
                obs, rewards, _ = engine.step(a0, a1)
                check(np.array_equal(rewards, counts), f"team reward: {where}")
                totals += rewards

            # Reuse the finished instance and replay all inputs. Compare one
            # original and one swapped start to fresh single-episode instances.
            agent.reset(SEEDS.copy(), role)
            singles = [submission.Agent(str(artifact)) for _ in range(2)]
            for i, single in enumerate(singles):
                single.reset([SEEDS[i]], role)
            for step, (batch, expected) in enumerate(history):
                where = f"{name} role={role} step={step}"
                check(agent.act_batch(batch) == expected, f"reset: {where}")
                for i, single in enumerate(singles):
                    check(single.act_batch([batch[i]]) == [expected[i]], f"singleton {i}: {where}")
            results.append(dict(
                map=name, role=role, random_spawn=case["random_spawn"],
                orders=totals.tolist(), mean_orders=float(totals.mean()),
                joint_actions_sha256=trace.hexdigest(), init_reset_s=init,
                batch_mean_ms=1000 * float(np.mean(times)),
                batch_p95_ms=1000 * float(np.percentile(times, 95)),
                batch_max_ms=1000 * max(times), act_total_s=sum(times),
            ))
            print(f"{name} role {role}: {totals.mean():.3f} orders, {sum(times):.3f}s inference",
                  flush=True)
    output.write_text(json.dumps(dict(import_s=import_time, conditions=results)), encoding="utf-8")


def verify(archive, output):
    from freeze import manifest, LIMIT
    files = manifest()
    with TemporaryDirectory(prefix="lab4-check-") as work:
        temp = Path(work).resolve()
        artifact = temp / "agent"
        check(archive.stat().st_size <= LIMIT, "archive too large")
        with zipfile.ZipFile(archive) as z:
            check(sorted(z.namelist()) == files, f"unexpected ZIP entries: {z.namelist()}")
            check(sum(f.file_size for f in z.infolist()) <= LIMIT, "expanded package too large")
            z.extractall(artifact)
        hashes = {}
        for name in files:
            data = (artifact / name).read_bytes()
            check(data == (SRC / name).read_bytes(), f"local and packaged {name} differ")
            hashes[name] = hashlib.sha256(data).hexdigest()

        runs = {}
        for label, directory in [("source", SRC), ("archive", artifact)]:
            result = temp / f"{label}.json"
            subprocess.run([sys.executable, "-I", "-B", str(SRC / "verify.py"), "--worker",
                            str(directory), str(result)], cwd=temp, check=True)
            runs[label] = json.loads(result.read_bytes())
        local, packed = [runs[key]["conditions"] for key in ("source", "archive")]
        check(len(local) == len(packed) == 2 * len(MAPS), "missing condition")
        for a, b in zip(local, packed):
            for key in ("map", "role", "orders", "joint_actions_sha256"):
                check(a[key] == b[key], f"replay mismatch: {key}, {a['map']}, {a['role']}")

    report = dict(
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), files_sha256=hashes,
        steps=STEPS, episodes=N, partner="balanced", env_seeds=ENV, agent_seeds=SEEDS,
        partner_seeds=PARTNER, swap_starts=True, singleton_indices=[0, 1],
        checks_passed=["zip_contents", "python_int_actions", "joint_actions", "orders",
                       "team_reward_vs_deliveries", "reset_replay", "batch_vs_singleton"],
        **runs,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {archive.name}. Results in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=ROOT / "oj.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "logs" / "verify.json")
    parser.add_argument("--worker", nargs=2, type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
    else:
        verify(args.zip, args.output)
