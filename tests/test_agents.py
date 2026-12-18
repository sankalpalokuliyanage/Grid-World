import unittest

from agents import QLearningAgent, RandomAgent
from environment import GridWorldEnvironment


class RandomAgentTests(unittest.TestCase):
    def test_all_four_actions_are_possible_even_at_a_corner(self):
        env = GridWorldEnvironment()
        agent = RandomAgent(seed=42)
        actions = {agent.select_action(env.START) for _ in range(100)}
        self.assertEqual(actions, {env.UP, env.DOWN, env.LEFT, env.RIGHT})

    def test_same_seed_repeats_choices_regardless_of_state(self):
        first = RandomAgent(seed=7)
        second = RandomAgent(seed=7)
        self.assertEqual(
            [first.select_action((4, 0)) for _ in range(30)],
            [second.select_action((0, 3)) for _ in range(30)],
        )


class QLearningTests(unittest.TestCase):
    def test_backup_and_terminal(self):
        agent = QLearningAgent(alpha=0.5, gamma=0.9)
        agent.q[(0, 4)][0] = 999
        agent.update((0, 3), 3, 100, (0, 4), True)
        self.assertEqual(agent.q[(0, 3)][3], 50)
        agent.update((0, 2), 3, -1, (0, 3), False)
        self.assertEqual(agent.q[(0, 2)][3], 22)
        self.assertEqual(len(agent.q), GridWorldEnvironment.num_states)
        self.assertNotIn((1, 1), agent.q)

    def test_exploration_and_validation(self):
        a = QLearningAgent(seed=3)
        s = GridWorldEnvironment.START
        a.q[s][1] = 2
        self.assertEqual(a.select_action(s, 0), 1)
        self.assertEqual(len({a.select_action(s, 1) for _ in range(100)}), 4)
        with self.assertRaises(ValueError):
            a.select_action(s, -1)
        for kwargs in (dict(alpha=0), dict(gamma=1.1)):
            with self.assertRaises(ValueError):
                QLearningAgent(**kwargs)
