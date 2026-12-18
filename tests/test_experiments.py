import unittest
from experiments import trial


class ExperimentTests(unittest.TestCase):
    def test_baseline_and_trained_performance(self):
        self.assertIsNone(trial(None, 42)[0])
        self.assertEqual(trial({}, 42)[1:], (93, 1, 1))
        self.assertEqual(trial({"gamma": 0}, 42, 10), trial({"gamma": 0}, 42, 10))
