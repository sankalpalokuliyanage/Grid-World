# Grid World · Teaching a robot to find the goal

**Two first moves cost exactly the same. How does a robot learn which one will pay off eight steps later?**

Start in the bottom-left corner. Reach the gold square without falling into the trap. Watch a robot try random moves, learn from rewards, and discover a shortest path across a 5 × 5 grid.

![Grid World report with a learned route, optimal directions, state heatmap, four action values per cell and training rewards](docs/report.svg)

[Run the simulator](#run-the-simulator) · [How learning works](#how-learning-works) · [Experiment results](#experiment-results) · [Tests](#tests)

## Run the simulator

Use Python 3.10 or newer. All code uses the standard library. The desktop simulator needs Tkinter and a graphical display. On Ubuntu or Debian, install `python3-tk` if Tkinter is missing.

```bash
git clone https://github.com/sankalpalokuliyanage/Grid-World.git
cd Grid-World
python simulator.py
```

1. In **Learn**, click **One step**. The mint robot moves and the number for its previous action changes. A blocked move also teaches the robot something.
2. Click **Run** for continuous training. Adjust the delay or pause to inspect a cell. Each cell shows four Q-values positioned in the directions they represent.
3. Click **Train 500 from scratch** to replace the current table with a fresh training run. Click **Run** in **Greedy test** to see the learned route without further updates.
4. Switch to **Random** and click **Run** to compare. **New episode** keeps the learned table. **Reset learning** clears it.

Changing modes starts a new episode. Learn mode continues across episodes. Test and Random stop at the goal, trap or step limit.

## Play by hand

```text
. . . . G
. # # . .
. . T . .
. # . # .
R . . . .
```

Run `python environment.py`. Use W, A, S or D followed by Enter. Press Q to quit.

| Symbol | Meaning | Reward |
| --- | --- | ---: |
| R | Robot, initially at (4, 0) | — |
| . | Ordinary move | −1 |
| # | Wall or edge collision, stay in place | −1 |
| T | Trap at (2, 2), episode ends | −100 |
| G | Goal at (0, 4), episode ends | +100 |

Rows increase downward and columns increase to the right. Moving from (4, 0) to (0, 4) requires at least four moves up and four right. Both outer routes work. Seven ordinary moves and the final goal reward give **100 − 7 = 93 points**.

## Train from the terminal

Run these commands from the repository folder. They work without opening the simulator.

```bash
python random_demo.py --seed 6 --delay 0
python main.py
python main.py --seed 7 --episodes 500 --alpha 0.2 --gamma 0.9 --epsilon 0.3 --decay 0.99 --limit 100 --out results/seed7
python experiments.py
```

The default training run uses seed 42. In our run it chose **→ → → → ↑ ↑ ↑ ↑**. Open the generated SVG in a browser to inspect your own results.

| File under `results/` | Contents |
| --- | --- |
| `training.csv` | Episode, exploration probability, total reward, length and outcome |
| `q_table.csv` | One row per non-wall cell, including the two zero-valued terminal rows |
| `report.svg` | Greedy route, value heatmap, directional Q-values and reward history |
| `experiments.csv` | Per-seed comparisons from `experiments.py` |

Use a different `--out` directory to keep earlier training runs. The simulator trains its own agent in memory.

## How learning works

In [agents.py](agents.py), each position has four estimates in the order **up, down, left, right**. The robot explores by choosing a random action with probability ε. Otherwise it chooses a highest-valued action, breaking ties randomly. Starting at 0.30, ε is multiplied by 0.99 after each episode.

The Bellman idea is to split a move’s value into the reward now and the discounted value of what comes next. Q-learning uses one observed transition to move its estimate toward that target.

```python
target = reward if done else reward + gamma * max(q[next_state])
q[state][action] += alpha * (target - q[state][action])
```

- **Alpha** controls how much of the prediction error is corrected on this visit.
- **Gamma** controls how much future rewards matter. The maximum estimates the value of the best next choice, even when the robot actually explores.
- **Terminal moves** have no future reward. The 100-step training limit cuts a walk short but leaves the next cell’s value in the update.

Suppose all estimates start at zero. Moving right from (0, 3) reaches the goal. With alpha 0.2 the first update gives **20**. Later, moving right from (0, 2) costs one point but leads to that promising cell. The target is **−1 + 0.9 × 20 = 17**, so the new estimate is **3.4**. Repeated visits carry useful information back toward the start.

### Read the report

The heatmap shows the largest Q-value at each cell. The start value is about **42.6** for the learned route because future rewards are discounted. The score **93** simply adds the rewards.

Arrows show learned choices. Gold dots show all shortest safe directions computed independently by [breadth-first search](optimal.py). The agent never sees this reference during training. Compare arrows with dots away from the highlighted route. A perfect run from the start can coexist with inaccurate estimates in rarely visited cells.

## Experiment results

[experiments.py](experiments.py) changes one setting at a time. Each learned configuration uses 500 episodes per seed across seeds 0–9. Each seed then gets 20 evaluation runs with learning off and a 100-step cap. Random uses the same evaluation budget. Optimal means reaching the goal in eight moves.

| Setting | Mean training score | Mean test score | Goal | Optimal |
| --- | ---: | ---: | ---: | ---: |
| Random | — | −107.43 | 11% | 0% |
| Default | 87.95 | 93 | 100% | 100% |
| Alpha 0.05 | 83.74 | 93 | 100% | 100% |
| Alpha 0.7 | 89.55 | 93 | 100% | 100% |
| Gamma 0 | −25.74 | −53.53 | 32.5% | 0% |
| Gamma 0.99 | 88.06 | 93 | 100% | 100% |
| Initial epsilon 0 | 90.83 | 93 | 100% | 100% |
| Initial epsilon 0.8 | 81.61 | 93 | 100% | 100% |
| No decay | 81.98 | 93 | 100% | 100% |

With gamma zero, the robot cannot credit earlier moves for the eventual goal. Epsilon zero worked here because untried actions start at zero while ordinary moves earn negative rewards. Random tie-breaking also helps it try alternatives. These numbers describe this fixed board. Repeated greedy evaluations can follow identical paths.

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite checks grid rules, seeded choices, Bellman updates, evaluation without learning, timeouts, shortest paths, SVG output, experiment reproducibility and simulator controls. The Tkinter test uses a hidden window and skips when no display is available.
