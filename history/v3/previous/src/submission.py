"""A cooperative schedule with a closed-loop best response to a different teammate."""

from pathlib import Path
import numpy as np

from coord import load_library, connect
from core import kitchen, choose
from dynamics import step, encode
from team import Team
from cross import Cross


class Episode:
    def __init__(self, agent, obs):
        self.k = kitchen(obs)
        self.role = agent.role
        self.option = choose(self.k.vector, agent.base)
        d2 = np.square(agent.response["features"] - self.k.vector).sum(axis=1)
        weights = 1 / (1.0e-7 + d2) ** 2
        scores = weights @ agent.response["value"][:, self.role, :]
        self.response = Cross(int(np.argmax(scores)), self.role)
        self.response.k = self.k
        self.team = Team(self.option)
        self.active = True
        self.expected = None
        self.plan = None
        entries = agent.library.get(tuple(map(tuple, obs["objects"])))
        if entries and obs["step"] == 0:
            self.plan = connect(self.k, encode(self.k, obs), entries)

    def act(self, obs):
        z = encode(self.k, obs)
        if self.expected is not None and self.expected != z:
            self.active = False
        if not self.active:
            return self.response.policy(z, obs["remaining"])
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
        self.library = load_library(root / "skills.npz")
        with np.load(root / "model.npz", allow_pickle=False) as weights:
            self.base = dict(weights)
        with np.load(root / "response.npz", allow_pickle=False) as weights:
            self.response = dict(weights)

    def reset(self, episode_seeds, role):
        self.role = role
        self.sessions = [None for _ in episode_seeds]

    def act_batch(self, observations):
        actions = []
        for i, obs in enumerate(observations):
            if self.sessions[i] is None:
                self.sessions[i] = Episode(self, obs)
            actions.append(int(self.sessions[i].act(obs)))
        return actions
