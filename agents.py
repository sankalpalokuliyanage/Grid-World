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


class QLearningAgent(RandomAgent):
    """Learn the discounted return of each move from each walkable cell."""

    def __init__(self, seed=None, alpha=0.2, gamma=0.9):
        super().__init__(seed)
        if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
            raise ValueError("Use 0 < alpha <= 1 and 0 <= gamma <= 1.")
        self.alpha = alpha
        self.gamma = gamma
        grid = GridWorldEnvironment
        self.q = {
            (r, c): [0.0] * grid.num_actions
            for r in range(grid.ROWS) for c in range(grid.COLS)
            if (r, c) not in grid.WALLS
        }

    def best_actions(self, state):
        values = self.q[state]
        best = max(values)
        return [a for a, value in enumerate(values) if value == best]

    def select_action(self, state, epsilon=0.1):
        if not 0 <= epsilon <= 1:
            raise ValueError("Use 0 <= epsilon <= 1.")
        if self.rng.random() < epsilon:
            return super().select_action(state)
        return self.rng.choice(self.best_actions(state))

    def update(self, state, action, reward, next_state, done):
        target = reward
        if not done:
            target += self.gamma * max(self.q[next_state])
        old = self.q[state][action]
        self.q[state][action] = old + self.alpha * (target - old)
