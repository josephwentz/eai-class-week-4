"""Greedy Manhattan agent for WarehouseEnv.

- Moves toward pickup when not carrying; toward dropoff when carrying.
- Chooses N/E/S/W that reduce Manhattan distance to the current goal.
- Falls back to a random valid move if none reduce the distance.
- Detects loops by tracking last N positions; when a loop is detected it triggers
  a short random escape for a few steps.

This file provides the GreedyAgent class and a small CLI demo when run as a
script.
"""
from __future__ import annotations

import random
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

try:
    # When used as a package
    from .warehouse_env import WarehouseEnv
except Exception:
    # When executed directly
    from warehouse_env import WarehouseEnv

MOVE_DELTAS = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}
MOVE_ACTIONS = list(MOVE_DELTAS.keys())


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class GreedyAgent:
    """Greedy Manhattan agent with loop detection and random escape.

    Parameters
    - loop_size: number of recent positions to track for loop detection.
    - escape_steps: how many random steps to take when a loop is detected.
    - rng: optional random.Random instance for reproducibility.
    """

    def __init__(
        self, 
        loop_size: int = 10, 
        escape_steps: int = 3, 
        rng: Optional[random.Random] = None
    ) -> None:
        self.loop_size = int(loop_size)
        self.escape_steps = int(escape_steps)
        self.rng = rng or random.Random()
        self.recent: Deque[Tuple[int, int]] = deque(maxlen=self.loop_size)
        self.escape_remaining = 0

    def act(self, obs: Dict[str, object], env: Optional[WarehouseEnv] = None) -> str:
        """Return an action string for the given observation.

        - obs: observation returned by env.reset() or env.step().
        - env: optional environment instance (used to query walls). If not
               provided, the agent will still act but may be less accurate when
               checking for walls outside of its local observation.
        """
        # Current robot coordinates
        r, c = obs["robot_pos"]

        # --- Loop detection and potential escape behavior ---
        # If the agent revisits a location seen within the recent history (but
        # not simply the immediate previous step) we assume it might be stuck in
        # a loop and trigger a short random escape sequence.
        prev_pos = self.recent[-1] if len(self.recent) > 0 else None
        if (r, c) in self.recent and prev_pos != (r, c):
            self.escape_remaining = max(self.escape_remaining, self.escape_steps)
        self.recent.append((r, c))

        # If currently escaping, take a random valid move for a few steps
        if self.escape_remaining > 0:
            self.escape_remaining -= 1
            move = self._random_valid_move((r, c), env)
            return move or "WAIT"

        # --- On-tile actions: PICK or DROP when standing on a goal tile ---
        if not obs.get("has_item", False) and obs.get("pickup_pos") == (r, c):
            return "PICK"
        if obs.get("has_item", False) and obs.get("dropoff_pos") == (r, c):
            return "DROP"

        # --- Determine the current navigation target (pickup or dropoff) ---
        target = None
        if not obs.get("has_item", False):
            target = obs.get("pickup_pos")
        else:
            target = obs.get("dropoff_pos")

        # If there is no known target (e.g., map missing pickup/dropoff), move randomly
        if target is None:
            move = self._random_valid_move((r, c), env)
            return move or "WAIT"

        # Current Manhattan distance to the target
        cur_dist = manhattan((r, c), target)

        # --- Greedy move selection ---
        # Evaluate all four cardinal moves and categorize them by whether they
        # decrease, keep, or increase the Manhattan distance to the target.
        reducing: List[str] = []
        non_increasing: List[str] = []
        for act in MOVE_ACTIONS:
            dr, dc = MOVE_DELTAS[act]
            nr, nc = r + dr, c + dc
            if self._is_wall(nr, nc, env):
                # Skip actions that would walk into a wall/bounds
                continue
            d = manhattan((nr, nc), target)
            if d < cur_dist:
                reducing.append(act)
            elif d == cur_dist:
                non_increasing.append(act)

        # Prefer strictly reducing moves, then non-increasing, else fallback to
        # a random valid move as a last resort.
        if reducing:
            if len(reducing) > 1:
                self.rng.shuffle(reducing)
            return reducing[0]
        if non_increasing:
            if len(non_increasing) > 1:
                self.rng.shuffle(non_increasing)
            return non_increasing[0]

        # No good move found -> pick any valid move to avoid getting stuck
        move = self._random_valid_move((r, c), env)
        return move or "WAIT"

    def _random_valid_move(
            self, 
            pos: Tuple[int, int], 
            env: Optional[WarehouseEnv]
        ) -> Optional[str]:
        r, c = pos
        valid = [act for act in MOVE_ACTIONS if not self._is_wall(r + MOVE_DELTAS[act][0], c + MOVE_DELTAS[act][1], env)]
        if not valid:
            return None
        return self.rng.choice(valid)

    def _is_wall(self, r: int, c: int, env: Optional[WarehouseEnv]) -> bool:
        # Prefer asking the env if available (handles full grid bounds correctly).
        if env is not None:
            try:
                return env._is_wall(r, c)
            except Exception:
                pass
        # Without env, be conservative and say "not a wall" (can't tell).
        # The agent using local_grid could be enhanced to check visibility.
        return False


if __name__ == "__main__":
    # Simple demo loop to watch the agent run in the environment.
    env = WarehouseEnv()
    agent = GreedyAgent()
    obs = env.reset()
    print(env.render_with_legend())
    for i in range(200):
        action = agent.act(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step {i+1:03d}: action={action} reward={reward:.2f}")
        print(env.render())
        if terminated or truncated:
            print("Episode finished: terminated=" + str(terminated) + " truncated=" + str(truncated))
            break
