import unittest

from agents import RandomAgent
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
