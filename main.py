"""Train a fresh agent and evaluate its greedy policy."""

import argparse
import csv
from pathlib import Path

from agents import QLearningAgent
from visualization import report
from training import summary, train, walk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--epsilon", type=float, default=0.3)
    parser.add_argument("--decay", type=float, default=0.99)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        agent = QLearningAgent(args.seed, args.alpha, args.gamma)
        history = train(agent, args.episodes, args.epsilon, args.decay, args.limit)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "training.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "epsilon", "reward", "steps", "outcome"])
        writer.writerows(history)
    with (args.out / "q_table.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "col", "up", "down", "left", "right"])
        for state, values in agent.q.items():
            writer.writerow([*state, *values])
    test = list(walk(agent, limit=args.limit))
    report(args.out / "report.svg", agent, history, test)
    score, length, outcome = summary(test)
    recent = history[-50:]
    print(f"Last {len(recent)} training episodes: {sum(r[2] for r in recent)/len(recent):.2f} mean reward")
    print(f"Greedy evaluation: {outcome}, {length} steps, {score} points")
    print(" ".join("UDLR"[s.action] for s in test))


if __name__ == "__main__":
    main()
