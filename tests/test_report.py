import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from xml.etree import ElementTree

from agents import QLearningAgent
from training import train, walk
from visualization import report


class ReportTests(unittest.TestCase):
    def test_single_episode_svg(self):
        agent = QLearningAgent(0)
        history = train(agent, 1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.svg"
            report(path, agent, history, list(walk(agent)))
            root = ElementTree.parse(path)
            self.assertEqual(len(root.findall(".//{*}rect")), 76)
            self.assertEqual(len(root.findall(".//{*}polyline")), 2)


class OptimalTests(unittest.TestCase):
    def test_reference(self):
        from optimal import distances, optimal_actions
        from environment import GridWorldEnvironment as Grid

        d = distances()
        self.assertEqual(len(d), Grid.num_states - 1)
        self.assertEqual(d[Grid.START], 8)
        self.assertEqual(optimal_actions(Grid.START, d), [Grid.UP, Grid.RIGHT])
        self.assertTrue(all(optimal_actions(s, d) for s in d if s != Grid.GOAL))
