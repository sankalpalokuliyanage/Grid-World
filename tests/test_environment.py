import unittest

from environment import GridWorldEnvironment


class GridWorldTests(unittest.TestCase):
    def setUp(self):
        self.env = GridWorldEnvironment()

    def test_moves_and_obstacles(self):
        e = self.env
        self.assertEqual(e.state, (4, 0))
        for action in (e.DOWN, e.LEFT):
            self.assertEqual(e.step(action), ((4, 0), -1, False))
        self.assertEqual(e.step(e.UP), ((3, 0), -1, False))
        self.assertEqual(e.step(e.RIGHT), ((3, 0), -1, False))
        self.assertEqual(e.step(e.DOWN), ((4, 0), -1, False))
        self.assertEqual(e.step(e.RIGHT), ((4, 1), -1, False))
        self.assertEqual(e.step(e.LEFT), ((4, 0), -1, False))

    def test_goal_and_trap(self):
        e = self.env
        for distance, target, reward in [(4, (0, 4), 100), (2, (2, 2), -100)]:
            actions = [e.UP] * distance + [e.RIGHT] * distance
            for action in actions[:-1]:
                self.assertEqual(e.step(action)[1:], (-1, False))
            self.assertEqual(e.step(actions[-1]), (target, reward, True))
            with self.assertRaises(RuntimeError):
                e.step(e.LEFT)
            self.assertEqual(e.reset(), (4, 0))
            self.assertFalse(e.done)

    def test_invalid_actions(self):
        for action in (True, 1.0, "up"):
            with self.assertRaises(TypeError):
                self.env.step(action)
        for action in (-1, 4):
            with self.assertRaises(ValueError):
                self.env.step(action)
        self.assertEqual(self.env.state, self.env.START)

    def test_map(self):
        self.assertEqual(self.env.render().splitlines(), [
            ". . . . G",
            ". # # . .",
            ". . T . .",
            ". # . # .",
            "R . . . .",
        ])
