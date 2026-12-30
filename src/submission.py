"""A cooperative schedule with a closed-loop best response to a different teammate."""

from pathlib import Path
import numpy as np

from coord import load_library, connect
from core import kitchen, choose
from dynamics import step, encode
from dispatch13 import attempt
from line14 import load14
import slope25
from selfanchor26 import Team as PriorPlanner30
class Team(PriorPlanner30):
    def pair(self,obs):
        import grocer30
        return grocer30.enhance(self,obs,super().pair(obs),'nashi',0)
import service22, terrain22, conveyor22
import router24, lazy25
import serve15
import switch16
import play17
import play18
import play19
from switch14 import hybrid
import routes10
import sync12
import sprint12
from passive12 import terrain
import relay_handoff
import universal9
import closing9
from robust import STATIC
from responder import Responder, load_values
from context_policy import read_tables


def yield_ingredient(k, z, i):
    """Find an in-lane counter that an approaching partner can reach after we back up."""
    own, other = z[i] // 4, z[1 - i] // 4
    offsets = (-k.w, k.w, 1, -1)
    for a, d in enumerate(offsets):
        if other - own == d or other - own == 2 * d:
            if other - own == 2 * d:
                # Hold the middle cell as soon as the other cook gives way.
                return a if own + d in k.floor else None
            if own - d not in k.floor:
                return a
            for face, delta in enumerate(offsets):
                if own + delta in k.counters and own + delta not in dict(z[5]):
                    return 5 if z[i] % 4 == face else face
    return None


def own_prior26(e, obs):
    import paths27
    return paths27.play(e, obs, Episode.prior25)


class Episode:
    def __init__(self, agent, obs):
        self.k = kitchen(obs)
        self.root24 = agent.root24
        self.surface24 = agent.maps24.get(tuple(map(tuple,obs["objects"])))
        self.config22 = agent.table22.get(tuple(map(tuple,obs["objects"])))
        self.pass22 = agent.pass22
        self.models14 = agent.routes14.get(tuple(map(tuple,obs["objects"])))
        self.role = agent.role
        self.option = choose(self.k.vector, agent.base)
        d2 = np.square(agent.response["features"] - self.k.vector).sum(axis=1)
        weights = 1 / (1.0e-7 + d2) ** 2
        scores = weights @ agent.response["value"][:, self.role, :]
        self.response = Responder(
            int(np.argmax(scores)),
            self.role,
            self.k,
            agent.table.get(tuple(map(tuple, obs["objects"]))),
        )
        self.team = Team(self.option)
        self.response.variants = agent.variants.get(tuple(map(tuple, obs["objects"])))
        self.response.original = self.response.table
        self.response.align = tuple(map(tuple, obs["objects"])) in agent.aligned
        self.active = True
        self.stalled = 0
        self.previous = None
        self.exchange = []
        self.expected = None
        self.plan = None
        entries = agent.library.get(tuple(map(tuple, obs["objects"])))
        self.response.unseen = not entries
        self.config16 = switch16.select(self,obs,agent.table16)
        self.config17 = play17.select(self,obs,agent.table17)
        self.config18 = play18.select(self,obs,agent.table18)
        self.config19 = play19.select(self,obs,agent.table19)
        self.opt15 = serve15.select(self,obs,agent.table15)
        self.response.service_model = agent.service.get(tuple(map(tuple,obs["objects"])))
        if entries and obs["step"] == 0:
            self.plan = connect(self.k, encode(self.k, obs), entries)
            board = tuple(map(tuple, obs["objects"]))
            extra = agent.bonus.get(board)
            if extra:
                self.plan = routes10.improve(self.k, encode(self.k, obs), self.plan, extra)
            extra = agent.cycle.get(board)
            if extra:
                self.plan = sync12.improve(self.k, encode(self.k, obs), self.plan, extra)
            extra = agent.shortcuts24.get(board)
            if extra:
                self.plan = routes10.improve(self.k, encode(self.k, obs), self.plan, extra)

            extra = agent.anchors29.get(board)
            if extra:
                self.plan = routes10.improve(self.k, encode(self.k, obs), self.plan, extra)

        import lifetime25
        lifetime25.prepare(self)
        if self.surface24==3:
            import pastry30
            pastry30.select(self,obs,'puff')

    def act(self, obs):
        if self.surface24 is None and not self.k.bridge:
            import festival30
            return festival30.act(self,obs,Episode.standard30,{3: 0})
        return self.standard30(obs)

    def standard30(self, obs):
        if self.surface24==3 and obs["players"][self.role]["position"][0]>self.k.w//2:
            import twin30
            return twin30.play(self,obs,Episode.regular30,('pistachio',),8,24,3,5)
        return self.regular30(obs)

    def regular30(self, obs):
        mode = {None: 3, 5: 2, 6: 2, 7: 3, 9: 3}.get(self.surface24)
        if mode is not None and obs["step"] >= 315 and not self.k.bridge:
            import lastmeal29
            return lastmeal29.respond(self, obs, Episode.normal29, mode)
        return self.normal29(obs)

    def normal29(self, obs):
        import standin29
        return standin29.apply(self, obs, Episode.default29, {10: 5, 12: 5, 13: 5})

    def default29(self, obs):
        if self.surface24 == 7:
            import conductor29
            return conductor29.action(self, obs, Episode.route29, ('silver', 8, 0))
        if self.surface24 == 0:
            import remote29
            return remote29.go(self, obs, Episode.route29, ('frost', 17, 10, 0))
        return self.route29(obs)

    def route29(self, obs):
        if self.surface24 in (1, 2, 8):
            import courier28
            return courier28.choice(self, obs, Episode.before28_0, *courier28.PAN[self.surface24])
        return self.before28_0(obs)

    def before28_0(self, obs):
        if self.surface24 in (6, 7):
            import rescue27
            return rescue27.play(self, obs, Episode.next27_3, {6: 0, 7: 2}[self.surface24])
        return self.next27_3(obs)

    def next27_3(self, obs):
        if self.surface24 in (3, 4, 7, 5):
            import lunch27
            return lunch27.play(self, obs, Episode.next27_2)
        return self.next27_2(obs)

    def next27_2(self, obs):
        if self.surface24 is None and self.response.unseen and self.k.bridge and self.k.onions and self.k.plates:
            import chain27
            return chain27.choose(self, obs, Episode.next27_1, 22)
        return self.next27_1(obs)

    def next27_1(self, obs):
        if self.surface24 is None and self.response.unseen and not self.k.bridge:
            import coral27
            import profile29
            return profile29.play(self, obs, Episode.next27_0, coral27.CONFIG, {0: ('meadow2000', 1, 6), 1: ('shoal4800', 1, 9), 2: ('summitpass1200', 1, 16)})
        return self.next27_0(obs)

    def next27_0(self, obs):
        if self.surface24 is None and not self.k.bridge:
            import clear27
            return clear27.play(self, obs, Episode.before27, 1)
        if self.surface24 in (2,):
            import bridgegate27
            return bridgegate27.play(self, obs, Episode.before27, bridgegate27.CONFIG[self.surface24], 4)
        return self.before27(obs)

    def before27(self, obs):
        if self.surface24 in (1, 3, 4, 5, 6, 7, 9):
            import router27
            def params(name):
                if name == "moves":
                    return self.root24 / "coast26_moves.npz"
                return self.root24 / ("fit25_" + name + ".npz")
            return router27.play(self, obs, Episode.core26, params, 2)
        return self.core26(obs)

    def core26(self, obs):
        root = self.root24
        if self.surface24 is None:
            if self.response.unseen and self.k.bridge:
                import dockplus26
                return dockplus26.choose(self, obs, Episode.prior25,
                    lambda key: root / ("inlet26_" + key + ".npz"), 2)
            if self.response.unseen and not self.k.bridge:
                import connected26
                import breakwater26
                from work13 import area
                where = area(self.k)
                if where == 2 or where == 3 and connected26.critical(self.k):
                    if not self.active:
                        return connected26.choose(self, obs, own_prior26)
                elif where in (0, 1, 3):
                    return breakwater26.act(self, obs, Episode.prior25 if self.active else own_prior26,
                        lambda name: root / ("coast26_" + name + ".npz"))
                elif not self.active:
                    return own_prior26(self, obs)
            return self.prior25(obs)
        if self.surface24 == 9:
            import clockwork26
            return clockwork26.control(self, obs, Episode.prior25,
                lambda name: root / ("clock26_" + name + ".npz"), 1)
        import march26
        return march26.control(self, obs, Episode.prior25,
            lambda name: root / ({"moves": "coast26_moves.npz", "coast": "coast26_class.npz"}.get(name, "fit25_" + name + ".npz")),
            lambda m: root / ("rail25_" + str(m) + ".npz"),
            lambda tag: root / ("rail26_" + tag + ".npz"), 1)

    def prior25(self, obs):
        return router24.control(self, obs, Episode.v22act)

    def v22act(self, obs):
        if not self.active:
            if self.config22 is not None:
                return service22.choose(self,obs,Episode.v19act,self.config22)
            if self.response.unseen and not self.k.bridge:
                return terrain22.choose(self,obs,Episode.v19act)
            if not self.response.unseen and conveyor22.eligible(self.k):
                return conveyor22.choose(self,obs,Episode.v19act,self.pass22)
        return self.v19act(obs)

    def v19act(self, obs):
        if not self.active and self.config19 is not None:
            return play19.choose(self,obs,Episode.v18act)
        return self.v18act(obs)

    def v18act(self, obs):
        if not self.active and self.config18 is not None:
            return play18.choose(self,obs,Episode.v17act)
        return self.v17act(obs)

    def v17act(self, obs):
        if not self.active and self.config17 is not None:
            return play17.choose(self,obs,Episode.v16act)
        return self.v16act(obs)

    def v16act(self, obs):
        if not self.active and self.config16 is not None:
            return switch16.choose(self,obs,Episode.v15act)
        return self.v15act(obs)

    def v15act(self, obs):
        if not self.active and self.opt15 is not None:
            return serve15.follow(self,obs,Episode.v14act)
        return self.v14act(obs)

    def v14act(self, obs):
        if not self.active and self.models14 is not None:
            mode,nets=self.models14
            return hybrid(self,obs,mode,nets,Episode.v13act)
        return self.v13act(obs)

    def v13act(self, obs):
        k = self.k
        if not self.active:
            move = attempt(self,encode(k,obs),obs["remaining"])
            if move is not None:
                return move
        if (not self.active and obs["remaining"] <= 55 and not k.feed and not k.bridge
                and (k.ring or (len(k.onions) == 1 and terrain(k)))):
            variant = 4 if k.ring else 2
            return sprint12.choose(self, obs, encode(k, obs), variant, Episode.original_act)
        return self.original_act(obs)

    def original_act(self, obs):
        z = encode(self.k, obs)
        if self.expected is not None and self.expected != z:
            self.active = False
        if not self.active:
            supply = universal9.response(self, z, obs["remaining"])
            if supply is None:
                supply = relay_handoff.response(self, z, obs["remaining"])
            if supply is not None:
                return supply
            i = self.role
            if self.previous == z[2:]:
                self.stalled += 1
            else:
                self.stalled = 0
            self.previous = z[2:]
            if self.exchange:
                if z[i + 2] == 1 and z[3 - i] == 1:
                    self.response.reset_motion()
                    return self.exchange.pop()
                self.exchange.clear()
            if (
                self.stalled >= 15
                and not (self.response.special and self.response.generic.mode == STATIC)
                and z[i + 2] == 3
                and z[3 - i] == 1
                and not self.k.bridge
                and min(z[4]) > 20
            ):
                a = yield_ingredient(self.k, z, i)
                if a is not None:
                    self.response.reset_motion()

                    if a == 5:
                        toward = (-self.k.w, self.k.w, 1, -1).index(
                            z[1 - i] // 4 - z[i] // 4
                        )
                        self.exchange = [4] * 5 + [toward ^ 1]
                    return a
            action = self.response.policy(z, obs["remaining"])
            if obs["remaining"] <= 23 and not (self.response.unseen and self.k.ring):
                last = closing9.finish(self.k, z, i, obs["remaining"], 1)
                if last is not None and last != action:
                    self.response.reset_motion()
                    return last
            return action
        t = obs["step"]
        if self.plan:
            pair = self.plan[t] if t < len(self.plan) else (4, 4)
        else:
            pair = self.team.pair(obs)
        self.expected, _ = step(self.k, z, *pair)
        return pair[self.role]


class Agent:
    def __init__(self, artifact_dir):
        root = Path(artifact_dir)
        self.root24 = root
        self.maps24 = router24.layout(root / "response24.npz")
        self.table22 = lazy25.service(root / "service22.npz")
        self.pass22 = conveyor22.load(root / "conveyor22.npz")
        self.table19 = lazy25.policy(root / "actors19.npz")
        self.table18 = play18.load(root / "actors18.npz")
        self.table17 = play17.load(root / "actors17.npz")
        self.table16 = switch16.load(root / "actors16.npz")
        self.table15 = serve15.load(root / "actors15.npz")
        self.routes14 = load14(root / "actors14.npz")
        self.bonus = load_library(root / "extra10.npz")
        self.shortcuts24 = load_library(root / "shortcuts24.npz")
        self.anchors29 = load_library(root / "anchors29.npz")
        self.cycle = load_library(root / "cycle12.npz")
        with np.load(root / "timing8.npz", allow_pickle=False) as data:
            self.service = {tuple(map(tuple,data[key].tolist())): int(data['model'+key[5:]]) for key in data.files if key.startswith('board')}
        with np.load(root / "alignment.npz", allow_pickle=False) as menus:
            self.aligned = {tuple(map(tuple, menus[key].tolist())) for key in menus.files}
        self.variants = read_tables(root / "special6.npz")
        tables = load_values(root / "values.npz")
        with np.load(root / "gate.npz", allow_pickle=False) as selector:
            self.table = {
                g: table
                for (g, table), on in zip(tables.items(), selector["enabled"])
                if on
            }
        self.library = load_library(root / "skills.npz")
        with np.load(root / "model.npz", allow_pickle=False) as weights:
            self.base = dict(weights)
        with np.load(root / "response.npz", allow_pickle=False) as weights:
            self.response = dict(weights)

    def reset(self, episode_seeds, role):
        self.role = role
        self.sessions = [None for _ in episode_seeds]

    def act_batch(self, observations):
        import lifetime25
        import cadence24
        return lifetime25.call(Agent._each24,self,observations,extra=(cadence24.layout,cadence24.second_layout,slope25.workshop))

    def _each24(self, observations):
        actions = []
        for i, obs in enumerate(observations):
            if self.sessions[i] is None:
                self.sessions[i] = Episode(self, obs)
            actions.append(int(self.sessions[i].act(obs)))
        return actions
