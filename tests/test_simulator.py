import tkinter as tk
import unittest

from simulator import Simulator


class SimulatorTests(unittest.TestCase):
    def test_controls(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            if "display" in str(exc):
                self.skipTest(str(exc))
            raise
        root.withdraw()
        self.addCleanup(root.destroy)
        lab = Simulator(root)
        lab.toggle()
        self.assertIsNotNone(lab.timer)
        lab.pause()
        lab.batch()
        for _ in range(8):
            lab.single()
        self.assertEqual((lab.end, lab.score), ("goal", 93))
        lab.mode.set("Random")
        lab.restart()
        lab.single()
        self.assertEqual(lab.steps, 1)
        lab.reset()
        self.assertEqual(lab.episodes, 0)
