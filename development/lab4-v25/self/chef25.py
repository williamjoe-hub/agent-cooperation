"""Evaluate a second storage plan when the original partner is still active."""
from pantry25 import Team as Pantry
from supply25 import Team as Supply
from cadence24 import Team as Regular


class Team(Regular):
    def pair(self,obs):
        if self.k is not None:
            self.__class__=Supply if self.k.bridge else Pantry
            return self.pair(obs)
        return super().pair(obs)
