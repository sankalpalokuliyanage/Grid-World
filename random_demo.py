"""Watch a random agent play one episode with a limit on the number of moves."""

import argparse
import time

from agents import RandomAgent
from environment import GridWorldEnvironment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Repeat a particular walk")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--delay", type=float, default=0.3, help="Seconds between moves")
    args = parser.parse_args()
    if args.max_steps < 1 or args.delay < 0:
        parser.error("Use a positive step limit and a non-negative delay.")

    env = GridWorldEnvironment()
    agent = RandomAgent(seed=args.seed)
    directions = {env.UP: "Up", env.DOWN: "Down", env.LEFT: "Left", env.RIGHT: "Right"}
    score = 0
    print("R = robot, # = wall, T = trap, G = goal")
    print(env.render())
    for step in range(1, args.max_steps + 1):
        time.sleep(args.delay)
        previous = env.state
        action = agent.select_action(previous)
        state, reward, done = env.step(action)
        score += reward
        blocked = " (blocked)" if state == previous else ""
        print(f"\nStep {step}: {directions[action]}{blocked} | Reward {reward:+d} | Score {score}")
        print(env.render())
        if done:
            print("Goal reached!" if state == env.GOAL else "Fell into the trap!")
            break
    else:
        print("Step limit reached.")


if __name__ == "__main__":
    main()
