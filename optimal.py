"""Independent shortest-path reference for the fixed deterministic board."""

from collections import deque
from environment import GridWorldEnvironment as Grid


def distances():
    """Count safe moves to the goal by breadth-first search from the goal."""
    result = {Grid.GOAL: 0}
    queue = deque([Grid.GOAL])
    while queue:
        r, c = queue.popleft()
        for dr, dc in Grid.MOVES.values():
            nxt = r + dr, c + dc
            if not (0 <= nxt[0] < Grid.ROWS and 0 <= nxt[1] < Grid.COLS):
                continue
            if nxt in Grid.WALLS or nxt == Grid.TRAP or nxt in result:
                continue
            result[nxt] = result[r, c] + 1
            queue.append(nxt)
    return result


def optimal_actions(state, distance):
    r, c = state
    return [a for a, (dr, dc) in Grid.MOVES.items()
            if distance.get((r + dr, c + dc)) == distance[state] - 1]
