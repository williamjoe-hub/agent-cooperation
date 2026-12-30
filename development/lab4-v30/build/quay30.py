"""Counter handoff. Account for the trip after a pickup and the order of interactions."""
from shelf29 import Quay
from option25 import paths

class Reach(Quay):
    plate_bias = .5
    extra_onion = True
    immediate_plate = True

    def features(self, z, t):
        x, h = super().features(z, t)
        i = self.i
        if z[2 + i] != 1:
            return x, h
        other = z[3 - i]
        timers = z[4]
        low, high = min(timers), max(timers)
        slots = self.items[:len(self.cells)]
        if self.side:
            # Start the plate trip while the final onion is in transit.
            if low == 21 and other != 5 and 5 not in slots and (other == 3 or 3 in slots):
                long_trip = paths(self.k, z[i])[self.k.plates[0]].d > 4
                h[9] += self.plate_bias * (4.0 if long_trip else 2.8)
                h[8] -= self.plate_bias * .45
        elif high > 20 and 3 in slots:
            self._before_plate(z[i], other, low, timers, slots, h)
        return x, h

    def _before_plate(self, pose, other, low, timers, slots, h):
        k = self.k
        pots = k.pots
        if 5 not in slots:
            if other != 5 and self.extra_onion:
                # An extra deposit must be nearby to justify leaving the pass.
                p = paths(k, pose)
                for a, item in enumerate(slots):
                    if item != 3:
                        continue
                    to_item = p[self.targets[a]]
                    if to_item.d < 7 and any(
                        timer > 20 and to_item.d + paths(k, to_item.end)[pot].d <= 7
                        for pot, timer in zip(pots, timers)
                    ):
                        h[a] += 4.6
            return
        if low > 20:
            return
        # One pot is cooking. Compare pickup -> serve with
        # onion -> other pot -> pickup -> serve, including the last facing turn.
        hot = pots[timers.index(low)]
        cold = pots[1 - timers.index(low)]
        goal = k.goals[0]
        dishes = [self.targets[a] for a, value in enumerate(slots) if value == 5]
        def finish(origin, elapsed):
            p = paths(k, origin)
            best = 150
            for cell in dishes:
                plate = p[cell]
                scoop = paths(k, plate.end)[hot]
                served = max(low + 1, elapsed + plate.d + scoop.d) + paths(k, scoop.end)[goal].d
                best = min(best, served)
            return best
        direct = finish(pose, 0)
        ready = paths(k, pose)
        chains = []
        for a, value in enumerate(slots):
            if value == 3:
                onion = ready[self.targets[a]]
                deposit = paths(k, onion.end)[cold]
                chains.append((finish(deposit.end, onion.d + deposit.d), a))
        first = min(time for time, _ in chains)
        if first <= direct + 5:
            for time, a in chains:
                if time == first:
                    h[a] += 7.5

    def move(self, z, t):
        u = super().move(z, t)
        if (u >= 0 and self.immediate_plate and self.i == 1 and not self.side
                and z[3] == 1 and z[2] == 5 and min(z[4]) <= 20):
            # Player 0 interacts first. Player 1 may receive in that same tick.
            sender, receiver = z[0], z[1]
            if sender % 4 == 2 and receiver % 4 == 3 and sender // 4 + 2 == receiver // 4:
                cell = sender // 4 + 1
                if cell in self.cells and not any(c == cell for c, _ in z[5]):
                    return 5
        return u

