"""A 5x5 grid. Positions are (row, column), starting at (0, 0) in the top left."""

from numbers import Integral


class GridWorldEnvironment:
    """Reach the goal while avoiding walls and the trap."""

    ROWS = 5
    COLS = 5
    START = (4, 0)
    GOAL = (0, 4)
    TRAP = (2, 2)
    WALLS = frozenset({(1, 1), (1, 2), (3, 1), (3, 3)})

    UP, DOWN, LEFT, RIGHT = range(4)
    MOVES = {
        UP: (-1, 0),
        DOWN: (1, 0),
        LEFT: (0, -1),
        RIGHT: (0, 1),
    }
    num_actions = len(MOVES)
    num_states = ROWS * COLS - len(WALLS)

    def __init__(self):
        self.reset()

    def reset(self) -> tuple[int, int]:
        """Start a new episode in the bottom-left corner."""
        self.state = self.START
        return self.state

    @property
    def done(self) -> bool:
        return self.state in (self.GOAL, self.TRAP)

    def step(self, action: int) -> tuple[tuple[int, int], int, bool]:
        """Return (next_state, reward, done). A blocked move still costs one point."""
        if self.done:
            raise RuntimeError("Episode finished. Call reset() before moving again.")
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("Action must be an integer.")
        if action not in self.MOVES:
            raise ValueError("Choose UP (0), DOWN (1), LEFT (2) or RIGHT (3).")

        row, col = self.state
        dr, dc = self.MOVES[action]
        next_row, next_col = row + dr, col + dc
        inside = 0 <= next_row < self.ROWS and 0 <= next_col < self.COLS
        if inside and (next_row, next_col) not in self.WALLS:
            self.state = (next_row, next_col)

        if self.state == self.GOAL:
            reward = 100
        elif self.state == self.TRAP:
            reward = -100
        else:
            reward = -1
        return self.state, reward, self.done

    def render(self) -> str:
        """Return a text map. R marks the robot, # a wall, T the trap and G the goal."""
        symbols = {wall: "#" for wall in self.WALLS}
        symbols[self.TRAP] = "T"
        symbols[self.GOAL] = "G"
        symbols[self.state] = "R"
        return "\n".join(
            " ".join(symbols.get((row, col), ".") for col in range(self.COLS))
            for row in range(self.ROWS)
        )


if __name__ == "__main__":
    env = GridWorldEnvironment()
    print(env.render())
    print("R = robot, # = wall, T = trap, G = goal")
    moves = {"w": env.UP, "s": env.DOWN, "a": env.LEFT, "d": env.RIGHT}
    score = 0
    while not env.done:
        try:
            key = input("Move with W/A/S/D or Q to quit: ").strip().lower()
        except EOFError:
            break
        if key == "q":
            break
        if key not in moves:
            continue
        state, reward, done = env.step(moves[key])
        score += reward
        print(env.render())
        print(f"State {state} | Reward {reward:+d} | Score {score}")
        if done:
            print("Goal reached!" if state == env.GOAL else "Fell into the trap!")
