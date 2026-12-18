"""Compare one change at a time on the same ten seeds."""

import csv
from pathlib import Path
from statistics import mean

from agents import QLearningAgent, RandomAgent
from training import summary, train, walk


SETTINGS = {
    "random": None,
    "default": {},
    "alpha=0.05": {"alpha": 0.05},
    "alpha=0.7": {"alpha": 0.7},
    "gamma=0": {"gamma": 0},
    "gamma=0.99": {"gamma": 0.99},
    "epsilon=0": {"epsilon": 0},
    "epsilon=0.8": {"epsilon": 0.8},
    "no decay": {"decay": 1},
}


def trial(settings, seed, episodes=500, evaluations=20):
    if settings is None:
        agent = RandomAgent(seed)
        training_reward = None
    else:
        agent = QLearningAgent(seed, settings.get("alpha", 0.2), settings.get("gamma", 0.9))
        history = train(agent, episodes, settings.get("epsilon", 0.3), settings.get("decay", 0.99))
        training_reward = mean(r[2] for r in history)
    agent.rng.seed(seed + 10000)
    results = [summary(list(walk(agent))) for _ in range(evaluations)]
    return (training_reward, mean(r[0] for r in results),
            mean(r[2] == "goal" for r in results), mean(r[0] == 93 for r in results))


def main():
    path = Path("results/experiments.csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["setting", "seed", "train_reward", "eval_reward", "goal_rate", "optimal_rate"])
        print("Setting         Train     Eval    Goal   Optimal")
        for label, settings in SETTINGS.items():
            runs = [trial(settings, seed) for seed in range(10)]
            for seed, run in enumerate(runs):
                writer.writerow([label, seed, *run])
            train_scores, scores, goals, optimal = zip(*runs)
            train_avg = "n/a" if settings is None else f"{mean(train_scores):.2f}"
            print(f"{label:13} {train_avg:>7} {mean(scores):8.2f} {mean(goals):7.1%} {mean(optimal):8.1%}")


if __name__ == "__main__":
    main()
