"""Agents that choose actions in Grid World."""

from random import Random

from environment import GridWorldEnvironment


class RandomAgent:
    """Choose each direction with equal probability, even at a wall."""

    def __init__(self, seed: int | None = None):
        self.rng = Random(seed)

    def select_action(self, state: tuple[int, int]) -> int:
        # Keep the same interface as a learning agent, but ignore the position.
        return self.rng.randrange(GridWorldEnvironment.num_actions)
