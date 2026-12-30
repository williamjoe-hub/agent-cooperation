"""Local congestion response for a known kitchen with a shared ingredient room.

Only the board geometry is cached. Release direction, delays and attempts are
private to each Episode. Wrap Episode.act as archway30.act(self, obs, previous).
"""
from functools import lru_cache

from dynamics import encode
from option25 import paths
from work13 import area
from rescue27 import send


@lru_cache(12)
def layout(k):
    if area(k) != 3 or any(len(x) != 1 for x in (k.onions, k.goals, k.plates)):
        return
    ends = []
    for station in (k.onions[0], k.goals[0], k.plates[0]):
        faces = [s for s, d in k.dist[station].items() if d == 1]
        if len(faces) != 1:
            return
        hub = faces[0] // 4
        sides = tuple(v // 4 for v in k.moves[faces[0]][:4] if v // 4 != hub)
        if len(sides) != 2:
            return
        cross = sum(sides) - hub
        if cross not in k.floor or cross == hub:
            return
        ends.append((station, hub, sides, cross))
    return tuple(ends)


class Archway:
    def __init__(self, ends):
        self.ends = ends
        self.previous = None
        self.last = 4
        self.linger = self.hold = self.still = self.carry = 0
        self.silent = self.clash = self.idle = 0
        self.exits = {}
        self.retry = 0
        self.side = self.from_hub = None
        self.reason = None

    def watch(self, k, z, i):
        self.reason = None
        before = self.previous
        self.previous = z
        j = 1 - i
        if before is None:
            return
        s, b = z[i], z[j]
        q = b // 4
        old = before[j]
        r = old // 4
        self.still = self.still + 1 if q == r else 0
        self.carry = self.carry + 1 if before[2+i] == z[2+i] else 0
        self.hold = self.hold + 1 if before[2+j] == z[2+j] else 0
        self.silent += 1
        self.idle = self.idle + 1 if z[4] == before[4] else 0
        self.clash = self.clash + 1 if k.moves[before[i]][self.last] // 4 != s // 4 else 0
        if self.hold == 0:
            point = r + (-k.w, k.w, 1, -1)[old % 4]
            if point in k.pots or point in k.goals:
                self.silent = 0
        _, hub, sides, corner = self.ends[0]
        if q == hub or q in sides or q == corner:
            self.linger = min(32, self.linger + 1)
        else:
            self.linger = max(0, self.linger - 3)
        # Actual departures are observable. A blocked turn towards our
        # position is evidence of an intended exit in that direction.
        if r == hub and b != old:
            move = k.moves[old][b % 4] // 4
            if move in sides:
                self.exits[move] = self.exits.get(move, 0) + (2 if r != q else 1)
        if q != self.from_hub or self.carry == 0:
            self.from_hub = None
            self.side = None
            self.retry = 0

    def corner(self, k, s, b, end):
        site, hub, sides, diag = end
        p, q = s // 4, b // 4
        if p == hub:
            return k.first[site][s]
        if q != hub:
            if p in sides:
                return k.first[site][s]
            route = paths(k, s, q).get(site)
            if route is not None:
                return route.first
            return
        self.from_hub = hub
        u, v = sides
        if self.side is None:
            diff = self.exits.get(u, 0) - self.exits.get(v, 0)
            if abs(diff) >= 3:
                self.side = v if diff > 0 else u
            elif p in sides:
                self.side = p
            else:
                self.side = min(sides, key=lambda c: k.dist[site][4*c])
        target = k.moves[b][b % 4] // 4
        if p in sides and self.side == p:
            if self.retry >= 9 or (self.retry >= 1 and target == p):
                self.side = u+v-p
                self.retry = 0
            else:
                self.retry += 1
                return k.first[site][s]
        if p == diag or p in sides:
            target = self.side if p == diag else diag
            return (-k.w, k.w, 1, -1).index(target - p)

    def route(self, k, z, i, a, flags):
        s, b = z[i], z[1-i]
        p, q = s // 4, b // 4
        h, g = z[2+i], z[3-i]
        ready = min(z[4])
        src, goal, dish = self.ends
        if flags & 1 and h == g == 1 and ready > 20:
            if (self.linger >= 10 and self.silent >= 20 and self.hold >= 16
                    and k.dist[src[0]][s] <= 5
                    and not any(x == 9 for _, x in z[5])):
                # Leave planned shelf pickups intact. Once the source square
                # clears, follow immediately before the partner doubles back.
                if a == 5 and k.first[src[0]][s] != 5:
                    return
                if not (sum(x == 3 for _, x in z[5]) >= ready-20
                        and k.dist[src[0]][s] > 2):
                    self.reason = "source"
                    return self.corner(k, s, b, src)
        if flags & 2 and self.still >= 6 and self.hold >= 10:
            if h == 9 and q == goal[1] and self.carry >= 10:
                self.reason = "delivery"
                return self.corner(k, s, b, goal)
            if (h == 1 and q == dish[1] and ready == 0 and self.carry >= 11
                    and self.idle >= 7 and not any(x in (5, 9) for _, x in z[5])):
                self.reason = "plate"
                return self.corner(k, s, b, dish)
        if (flags & 4 and self.still >= 10 and self.hold >= 10
                and self.carry >= 7 and self.idle >= 8
                and q not in (src[1], goal[1], dish[1]) and a != 5):
            # A cook camping one pot entrance does not obstruct every face.
            # Continue through a free approach even if it first moves away.
            if h == 9:
                sites = k.goals
            elif h == 5:
                sites = [c for c, timer in zip(k.pots, z[4]) if timer <= 20]
            elif h == 3:
                sites = [c for c, timer in zip(k.pots, z[4]) if timer > 20]
            else:
                return
            if not sites:
                return
            if (not self.clash and self.carry < 15 and
                    k.moves[s][a] // 4 != q):
                return
            route = paths(k, s, q)
            options = [(route[c].d, c, route[c].first) for c in sites if c in route]
            if options:
                _, c, step = min(options)
                self.reason = "detour"
                if h == 5 and step == 5 and z[4][k.pots.index(c)] > 0:
                    return 4
                return step


def act(e, o, old, flags=7):
    action = old(e, o)
    if e.active or e.surface24 is None:
        return action
    ends = layout(e.k)
    if ends is None:
        return action
    if not hasattr(e, "archway30"):
        e.archway30 = Archway(ends)
    guard = e.archway30
    z = encode(e.k, o)
    guard.watch(e.k, z, e.role)
    move = guard.route(e.k, z, e.role, action, flags)
    if move is not None and action != move:
        action = send(e, move)
        f = getattr(e, "forecast26", None)
        if hasattr(f, "probe"):
            f.probe.pick = -1
    guard.last = int(action)
    return action


def install(submission, args):
    old = submission.Episode.act
    flags = int(args[0]) if args else 7
    submission.Episode.act = lambda e, o: act(e, o, old, flags)
