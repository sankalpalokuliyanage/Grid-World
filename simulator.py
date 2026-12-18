"""Interactive Grid World laboratory. Run with python simulator.py."""

import tkinter as tk
from tkinter import ttk

from agents import QLearningAgent, RandomAgent
from environment import GridWorldEnvironment as Grid
from training import train, walk
from visualization import shade

NAVY, PANEL, WHITE, MINT = "#0a1628", "#182c46", "#edf6ff", "#62e9ce"
MUTED = "#afc3db"


class Simulator:
    def __init__(self, root):
        self.root = root
        root.title("Grid World  /  Learning lab")
        root.configure(bg=NAVY)
        self.mode = tk.StringVar(root, "Learn")
        self.speed = tk.IntVar(root, 180)
        self.timer = None
        self.board = tk.Canvas(root, width=530, height=566, bg=NAVY, highlightthickness=0)
        self.board.grid(row=0, column=0, padx=12, pady=12)
        side = tk.Frame(root, bg=NAVY)
        side.grid(row=0, column=1, sticky="n", padx=20, pady=20)

        def label(text, size, color):
            item = tk.Label(side, text=text, font=("Segoe UI", size, "bold"),
                            fg=color, bg=NAVY, justify="left")
            item.pack(anchor="w", pady=4)
            return item

        label("GRID WORLD", 20, WHITE)
        label("Learn  /  Test  /  Compare", 11, MINT)
        modes = ttk.Combobox(side, values=["Learn", "Greedy test", "Random"],
                             state="readonly", textvariable=self.mode, width=28)
        modes.pack(fill="x", pady=8)
        modes.bind("<<ComboboxSelected>>", lambda _: self.restart())
        self.stats = label("", 11, WHITE)
        self.status = label("", 11, MINT)
        self.play = ttk.Button(side, text="Run", command=self.toggle)
        self.play.pack(fill="x", pady=3)
        for name, callback in [("One step", self.single), ("New episode", self.restart),
                               ("Train 500 from scratch", self.batch), ("Reset learning", self.reset)]:
            ttk.Button(side, text=name, command=callback).pack(fill="x", pady=3)
        label("Delay per move (ms)", 10, MUTED)
        tk.Scale(side, from_=20, to=800, orient="horizontal", variable=self.speed,
                 bg=NAVY, fg=WHITE, troughcolor=PANEL, highlightthickness=0).pack(fill="x")
        self.readout = label("", 10, MUTED)
        self.reset()

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.play.config(text="Run")

    def reset(self):
        self.agent = QLearningAgent(42)
        self.random = RandomAgent(42)
        self.episodes = 0
        self.mode.set("Learn")
        self.restart()

    def batch(self):
        self.reset()
        train(self.agent)
        self.episodes = 500
        self.mode.set("Greedy test")
        self.restart()

    def restart(self):
        self.pause()
        self.pos = Grid.START
        self.steps = self.score = 0
        self.end = ""
        self.trail = set()
        self.learning = self.mode.get() == "Learn"
        self.epsilon = 0.3 * 0.99 ** self.episodes if self.learning else 0
        agent = self.random if self.mode.get() == "Random" else self.agent
        self.moves = walk(agent, self.epsilon, self.learning)
        self.status.config(text="Ready")
        self.draw()

    def advance(self):
        if self.end:
            self.restart()
        step = next(self.moves)
        self.trail.add(step.state)
        self.pos = step.next_state
        self.steps += 1
        self.score += step.reward
        self.end = step.outcome
        if self.end and self.learning:
            self.episodes += 1
        move = ("Up", "Down", "Left", "Right")[step.action]
        result = self.end or ("blocked" if step.state == self.pos else "")
        self.status.config(text=f"{move}   {step.reward:+d}   {result}")
        self.draw()

    def single(self):
        self.pause()
        self.advance()

    def toggle(self):
        if self.timer is not None:
            self.pause()
        else:
            self.tick()

    def tick(self):
        self.timer = None
        self.advance()
        if self.end and not self.learning:
            self.pause()
        else:
            self.play.config(text="Pause")
            self.timer = self.root.after(self.speed.get(), self.tick)

    def draw(self):
        board = self.board
        board.delete("all")

        def text(x, y, value, size=12, color=WHITE):
            board.create_text(x, y, text=value, font=("Segoe UI", size, "bold"), fill=color)

        show = self.mode.get() != "Random"
        for r in range(Grid.ROWS):
            for c in range(Grid.COLS):
                s = r, c
                x, y = 57 + 104*c, 57 + 104*r
                if s in Grid.WALLS:
                    bg, name = "#354258", "WALL"
                elif s == Grid.GOAL:
                    bg, name = "#875918", "GOAL"
                elif s == Grid.TRAP:
                    bg, name = "#9c364b", "TRAP"
                else:
                    bg, name = shade(max(self.agent.q[s])) if show else PANEL, ""
                board.create_rectangle(x-48, y-48, x+48, y+48, fill=bg, width=2,
                                       outline=MINT if s in self.trail else bg)
                if name:
                    text(x, y+30 if s == self.pos else y, name)
                elif show:
                    best = self.agent.best_actions(s)
                    for a, (dr, dc) in Grid.MOVES.items():
                        text(x+dc*31, y+dr*33, f"{self.agent.q[s][a]:.0f}", 10,
                             MINT if a in best else MUTED)
                    if len(best) == 1 and s != self.pos:
                        text(x, y, "↑↓←→"[best[0]], 18)
                if s == self.pos:
                    board.create_oval(x-15, y-15, x+15, y+15, fill=MINT, outline="")
                    text(x, y, "R", 12, NAVY)
        text(265, 546, "R   Robot      /      Outline   Trail      /      Mint   Best Q" if show
             else "R   Robot      /      Outline   Trail", 11, MUTED)
        eps = f"{self.epsilon:.3f}" if show else "n/a"
        self.stats.config(text=f"Trained episodes   {self.episodes}\nSteps   {self.steps} / 100     Score   {self.score}\nEpsilon   {eps}")
        q = self.agent.q[self.pos]
        self.readout.config(text=f"Current cell   {self.pos}\nUp {q[0]:.2f}     Down {q[1]:.2f}\nLeft {q[2]:.2f}    Right {q[3]:.2f}"
                            if show else "Random moves only")


if __name__ == "__main__":
    window = tk.Tk()
    Simulator(window)
    window.mainloop()
