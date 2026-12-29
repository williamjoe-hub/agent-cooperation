"""Load two independent sixteen-slot controllers in one process and interleave decisions."""

if __name__ == "__main__":
    import resource25

    resource25.wait()
import os, sys, time, gc, json, hashlib
import expense25 as ex
import lifetime25, lazy25, carriage25, play19


def install():
    ex.service22.load = lazy25.service
    play19.load = lazy25.policy
    prior_init = ex.submission.Episode.__init__
    prior_act = ex.submission.Agent.act_batch
    prior_control = ex.router24.control

    def init(e, *args):
        prior_init(e, *args)
        lifetime25.prepare(e)

    def act(agent, obs):
        return lifetime25.call(prior_act, agent, obs)

    def control(e, obs, v22):
        if (
            e.surface24 is None
            and not e.active
            and not e.k.bridge
            and e.response.unseen
            and not ex.ferry24.eligible(e.k)
        ):
            return carriage25.choose(
                e, obs, lambda e, o: ex.lastcall24.choose(e, o, v22)
            )
        return prior_control(e, obs, v22)

    ex.submission.Episode.__init__ = init
    ex.submission.Agent.act_batch = act
    ex.router24.control = control


class IndependentBatch:
    def __init__(self, j, peer, role, n):
        self.n = n
        self.role = role
        self.ally = ex.peer(peer)
        spec = ex.generate(
            ("open", "ring", "bottleneck", "multiroom")[j % 4], 6052991 + 1973 * j
        )
        seeds = [9035707 + 299932 * j + 1999 * v for v in range(n)]
        obs = [ex.initial(spec, x) for x in seeds]
        for o in obs[1::2]:
            o["players"].reverse()
        self.obs = obs
        self.ally.reset([x + 2 - role for x in seeds], 1 - role)
        self.agent = ex.submission.Agent(ex.src)
        self.agent.reset([x + role + 1 for x in seeds], role)
        self.trace = hashlib.sha256()
        self.count = [0] * n
        self.first = [400] * n
        self.times = []
        self.release = []
        self.stamps = []

    def tick(self, t):
        saved = gc.get_threshold()
        previous = getattr(self.agent.sessions[0], "release25", 0)
        start = time.perf_counter()
        cpu = time.process_time()
        ours = self.agent.act_batch(self.obs)
        dt = time.perf_counter() - start
        dc = time.process_time() - cpu
        assert gc.get_threshold() == saved
        assert len(ours) == self.n and all(type(a) is int and 0 <= a < 6 for a in ours)
        self.times.append((dt, dc))
        sessions = self.agent.sessions
        if not t:
            self.k = sessions[0].k
            assert all(
                e.k == self.k and e.surface24 is None and e.response.unseen
                for e in sessions
            )
            self.zs = [ex.encode(self.k, o) for o in self.obs]
            assert not ex.ferry24.eligible(self.k)
        for v, e in enumerate(sessions):
            if not e.active and self.first[v] == 400:
                self.first[v] = t
        after = getattr(sessions[0], "release25", 0)
        if after != previous:
            assert after == previous + 1 and not any(e.active for e in sessions)
            self.release.append(t)
        if not t or dt > 0.9 or t % 35 == 0 or after != previous:
            m = ex.memory()
            self.stamps.append([t, m])
            if m["peak_commit"] >= 1200:
                raise MemoryError(m)
        others = self.ally.act_batch(self.obs)
        self.trace.update(bytes(ours) + bytes(others))
        for v, (a, b) in enumerate(zip(ours, others)):
            self.zs[v], reward = ex.step(
                self.k, self.zs[v], *((int(b), a) if self.role else (a, int(b)))
            )
            self.count[v] += reward
            self.obs[v] = ex.decode(self.k, self.zs[v], t + 1)

    def result(self):
        trace = self.trace.hexdigest()
        assert self.release == list(range(max(self.first), max(self.first) + 3))
        return dict(
            trace=trace,
            scores=self.count,
            role=self.role,
            release=self.release,
            start_mismatch=self.first,
            total=ex.pack(self.times, 0, 400),
            early=ex.pack(self.times, 0, 20),
            post=ex.pack(self.times, 20, 400),
            memory=self.stamps,
            times=self.times,
        )


def compare(new, prior):
    for field in ("scores", "trace", "role", "start_mismatch"):
        assert new[field] == prior[field], (field, new[field], prior[field])
    return {f: prior[f] for f in ("trace", "total", "post")}


def main():
    j = int(sys.argv[1])
    peer = sys.argv[2]
    dest = ex.D / "duplex"
    dest.mkdir(exist_ok=True)
    roles = [int(x) for x in sys.argv[3]]
    assert roles in ([0], [1], [0, 1])
    install()
    start = time.perf_counter()
    cpu = time.process_time()
    cold = ex.memory()
    batches = [IndependentBatch(j, peer, r, 16) for r in roles]
    warm = ex.memory()
    for t in range(400):
        for b in batches:
            b.tick(t)
        if t % 80 == 0:
            print(
                j,
                roles,
                t,
                round(time.perf_counter() - start, 2),
                ex.memory(),
                flush=True,
            )
    report = dict(
        j=j,
        partner=peer,
        cold=cold,
        warm=warm,
        final=ex.memory(),
        wall=time.perf_counter() - start,
        cpu=time.process_time() - cpu,
        checks={},
        groups=[],
    )
    for b in batches:
        row = b.result()
        src = (
            ex.D / "scope-17" / "expense" / f"{j}-{b.role}-{peer}-carriage25-16-1.json"
        )
        original = dest / f"{j}-{peer}-{b.role}.json"
        if src.exists():
            prior = json.loads(src.read_bytes())["summary"]
            report["checks"][str(b.role)] = compare(row, prior)
        elif len(roles) > 1:
            prior = json.loads(original.read_bytes())["groups"][0]
            report["checks"][str(b.role)] = compare(row, prior)
        print(
            j,
            b.role,
            peer,
            sum(row["scores"]),
            row["trace"][:12],
            row["total"]["wall_seconds"],
            row["post"]["wall_seconds"],
            row["total"]["peak_wall"],
            report["final"]["peak_commit"],
            flush=True,
        )
        report["groups"].append(row)
    file = dest / f"{j}-{peer}-{sys.argv[3]}.json"
    file.write_text(json.dumps(report, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
