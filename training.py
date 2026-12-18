"""Shared episode loop for training, evaluation and the live simulator."""

from dataclasses import dataclass
from agents import QLearningAgent
from environment import GridWorldEnvironment


@dataclass(frozen=True)
class Step:
    state: tuple[int, int]
    action: int
    reward: int
    next_state: tuple[int, int]
    outcome: str


def walk(agent, epsilon=0, learn=False, limit=100):
    if limit < 1:
        raise ValueError("Step limit must be positive.")
    env = GridWorldEnvironment()
    for n in range(1, limit + 1):
        state = env.state
        if isinstance(agent, QLearningAgent):
            action = agent.select_action(state, epsilon)
        else:
            action = agent.select_action(state)
        nxt, reward, done = env.step(action)
        if learn:
            agent.update(state, action, reward, nxt, done)
        # A time limit stops the rollout but is not a terminal grid cell.
        outcome = "timeout" if n == limit else ""
        if done:
            outcome = "goal" if nxt == env.GOAL else "trap"
        yield Step(state, action, reward, nxt, outcome)
        if done:
            break


def summary(steps):
    return sum(s.reward for s in steps), len(steps), steps[-1].outcome


def train(agent, episodes=500, epsilon=0.3, decay=0.99, limit=100):
    if episodes < 1 or not 0 <= decay <= 1:
        raise ValueError("Use positive episodes and decay between 0 and 1.")
    history = []
    for episode in range(1, episodes + 1):
        steps = list(walk(agent, epsilon, True, limit))
        history.append((episode, epsilon, *summary(steps)))
        epsilon *= decay
    return history
