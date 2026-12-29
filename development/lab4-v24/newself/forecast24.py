"""Finish the incumbent's scheduled suffix searches on predicted self-play states."""
from early24 import Team as Prior
from dynamics import decode, encode, step
from transfer8 import eligible
from duet24 import layout, improve


# Every original search rewrites only its own suffix. At real tick t
# evaluate these deterministic searches through FORECAST[t], then emit
# just the action for t. The trajectory starts at this episode's observation.
FORECAST = {2: 3, 3: 5, 4: 7, 5: 9, 6: 11, 7: 13,
            8: 15, 9: 17, 10: 19, 11: 21, 12: 24}
EARLY = {2: 0, 3: 15000, 4: 30000, 5: 45000,
         7: 60000, 8: 75000, 9: 90000, 10: -1, 11: -2}


class Team(Prior):
    def pair(self, obs):
        t = obs['step']
        if t == 2:
            actual = super().pair(obs)
            if (self.k is None or self.start != 0 or not eligible(self.k)
                    or len(self.actions) <= 24 or layout(self.k) is None):
                return actual
            self.future = (3, step(self.k, encode(self.k, obs), *actual)[0])
        if t > 24 or t < 2 or not getattr(self, 'future', None):
            return super().pair(obs)
        if t in FORECAST:
            u, state = self.future
            while u <= FORECAST[t] and u < len(self.actions):
                if u % 2 or u == 24:
                    super().pair(decode(self.k, state, u))
                if u >= len(self.actions):
                    break
                state = step(self.k, state, *self.actions[u])[0]
                u += 1
            self.future = u, state
            plan = layout(self.k)
            if t in EARLY:
                last = EARLY[t]
                if last == -1:
                    plan.connect()
                elif last == -2:
                    plan.finish()
                else:
                    plan.advance(last)
            elif u > 24:
                plan.finish()
                new = improve(plan, encode(self.k, obs), self.actions[t:], 400-t, self.option)
                self.actions = self.actions[:t]+new
        if t < len(self.actions):
            return list(self.actions[t])
        return self.backup.pair(obs)

