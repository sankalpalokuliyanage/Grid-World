import unittest
from copy import deepcopy

from agents import QLearningAgent, RandomAgent
from training import summary, train, walk


class TrainingTests(unittest.TestCase):
    def test_shortest_route_without_learning_during_evaluation(self):
        a = QLearningAgent(seed=42)
        history = train(a)
        self.assertEqual(len(history), 500)
        self.assertAlmostEqual(history[1][1], 0.297)
        table = deepcopy(a.q)
        self.assertEqual(summary(list(walk(a))), (93, 8, "goal"))
        self.assertEqual(table, a.q)

    def test_timeout_and_reproducibility(self):
        self.assertEqual(summary(list(walk(RandomAgent(1), limit=1))), (-1, 1, "timeout"))
        self.assertEqual(train(QLearningAgent(3), 8), train(QLearningAgent(3), 8))
        with self.assertRaises(ValueError):
            train(QLearningAgent(), episodes=0)
