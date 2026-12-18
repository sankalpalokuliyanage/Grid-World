"""Save a standalone SVG report using only the standard library."""

from optimal import distances, optimal_actions
from environment import GridWorldEnvironment as Grid


def shade(value):
    t = min(1, max(0, value / 100))
    return f"#{int(29 - 15*t):02x}{int(46 + 69*t):02x}{int(72 + 45*t):02x}"


def report(path, agent, history, test):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 862" width="1080" height="862">',
             '<rect width="1080" height="862" rx="20" fill="#0a1628"/>']
    mint, white, muted = "#62e9ce", "#f2f7ff", "#adc3da"

    def text(x, y, label, size=16, color=white, anchor="middle"):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="sans-serif" '
                     f'font-size="{size}" fill="{color}">{label}</text>')

    text(36, 43, "GRID WORLD    /    Q-LEARNING", 18, mint, "start")
    text(1044, 43, f"Greedy run   ·   {test[-1].outcome}   /   {len(test)} moves   /   {sum(s.reward for s in test)} points", 18, white, "end")
    distance = distances()
    visited = {s.state for s in test}
    for panel, title in enumerate(("Greedy policy", "State value", "Action values")):
        left = 36 + panel * 344
        text(left, 92, title, 23, white, "start")
        for row in range(Grid.ROWS):
            for col in range(Grid.COLS):
                s = row, col
                x, y = left + 32 + col * 64, 138 + row * 64
                special = "Wall" if s in Grid.WALLS else "Goal" if s == Grid.GOAL else "Trap" if s == Grid.TRAP else ""
                fill = {"Wall": "#364155", "Goal": "#885814", "Trap": "#9d3949"}.get(special, "#192d47")
                if not special and panel == 1:
                    fill = shade(max(agent.q[s]))
                border = mint if panel == 0 and s in visited else fill
                parts.append(f'<rect x="{x-29}" y="{y-29}" width="58" height="58" rx="8" fill="{fill}" stroke="{border}" stroke-width="2"/>')
                if special:
                    text(x, y+5, special, 14, muted if special == "Wall" else white)
                elif panel == 0:
                    best = agent.best_actions(s)
                    text(x, y+6, "↑↓←→"[best[0]] if len(best)==1 else "tie", 21)
                    valid = optimal_actions(s, distance)
                    for a in valid:
                        dr, dc = Grid.MOVES[a]
                        parts.append(f'<circle cx="{x+dc*25}" cy="{y+dr*25}" r="2.6" fill="#ffcc67"/>')
                    if s == Grid.START:
                        text(x, y+23, "START", 10, mint)
                elif panel == 1:
                    text(x, y+6, f"{max(agent.q[s]):.1f}", 17)
                else:
                    for a, (dr, dc) in Grid.MOVES.items():
                        text(x+dc*14, y+4+dr*18, round(agent.q[s][a]), 11,
                             mint if a in agent.best_actions(s) else white)
        text(left, 452, ("Outlined cells = greedy run", "Best estimated return per cell",
                         "Up / down / left / right, rounded")[panel], 15, muted, "start")

    window = min(20, len(history))
    text(36, 510, "Episode reward", 23, white, "start")
    text(1044, 510, f"Blue: raw     /     Mint: trailing mean (up to {window})", 16, mint, "end")
    scores = [r[2] for r in history]
    low = min(-100, min(scores))
    def y_pos(v):
        return 536 + (100-v)*185/(100-low)

    for level in (100, 0, low):
        y = y_pos(level)
        text(83, y+5, level, 14, muted, "end")
        parts.append(f'<path d="M94 {y} H1040" stroke="#314560"/>')
    means = []
    for i in range(len(scores)):
        chunk = scores[max(0, i-window+1):i+1]
        means.append(sum(chunk)/len(chunk))
    for series, color, width in ((scores, "#5983ae", 1.5), (means, mint, 3)):
        points = " ".join(f"{94+946*i/max(1,len(scores)-1):.2f},{y_pos(v):.2f}" for i,v in enumerate(series))
        parts.append(f'<polyline points="{points}" stroke="{color}" stroke-width="{width}" fill="none"/>')
        if len(series) == 1:
            parts.append(f'<circle cx="94" cy="{y_pos(series[0])}" r="4" fill="{color}"/>')
    text(94, 756, "Episode 1", 15, muted, "start")
    text(1040, 756, f"Episode {len(scores)}", 15, muted, "end")
    shortest = distance[Grid.START]
    verdict = "Shortest route reached" if test[-1].outcome == "goal" and len(test) == shortest else "Shortest route missed"
    text(36, 808, f"Gold dots mark optimal directions   /   {shortest} moves from start   /   {verdict}", 18, "#ffcc67", "start")
    text(36, 837, "Arrows show learned choices. A dot on a different edge shows another shortest move or a missed opportunity.", 15, muted, "start")
    path.write_text("\n".join(parts + ["</svg>"]), encoding="utf-8")
