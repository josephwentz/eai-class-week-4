from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import heapq
import time

from warehouse_env import WarehouseEnv

@dataclass
class SearchResult:
    """Result from UCS search with path and statistics."""
    path: Optional[List[str]]
    nodes_expanded: int
    path_length: int
    computation_time: float

def uniform_cost_search(env: WarehouseEnv, start: Tuple[int, int], pickup: Tuple[int, int], dropoff: Tuple[int, int]) -> SearchResult:
    """Perform Uniform Cost Search to find the lowest-cost path from start to goal.

    Returns a SearchResult containing the path, nodes expanded, path length, and computation time.
    Two-phase search: first from start to pickup (with PICK), then from pickup to dropoff (with DROP).
    """
    start_time = time.time()
    
    # Phase 1: Search from start to pickup, then PICK
    path_to_pickup = _ucs_phase(env, start, pickup, action_at_goal="PICK")
    nodes_expanded_phase1 = len(path_to_pickup[1]) if path_to_pickup else 0
    
    if path_to_pickup is None:
        computation_time = time.time() - start_time
        return SearchResult(
            path=None,
            nodes_expanded=nodes_expanded_phase1,
            path_length=0,
            computation_time=computation_time
        )
    
    path1, explored1 = path_to_pickup
    
    # Phase 2: Search from pickup to dropoff, then DROP
    path_to_dropoff = _ucs_phase(env, pickup, dropoff, action_at_goal="DROP")
    nodes_expanded_phase2 = len(path_to_dropoff[1]) if path_to_dropoff else 0
    
    if path_to_dropoff is None:
        computation_time = time.time() - start_time
        return SearchResult(
            path=None,
            nodes_expanded=nodes_expanded_phase1 + nodes_expanded_phase2,
            path_length=0,
            computation_time=computation_time
        )
    
    path2, explored2 = path_to_dropoff
    full_path = path1 + path2
    
    computation_time = time.time() - start_time
    return SearchResult(
        path=full_path,
        nodes_expanded=nodes_expanded_phase1 + nodes_expanded_phase2,
        path_length=len(full_path),
        computation_time=computation_time
    )


def _ucs_phase(env: WarehouseEnv, start: Tuple[int, int], goal: Tuple[int, int], action_at_goal: Optional[str] = None) -> Optional[Tuple[List[str], set]]:
    """Helper function: UCS from start to goal position.
    
    Args:
        env: The warehouse environment
        start: Starting position
        goal: Goal position
        action_at_goal: If provided, append this action when goal is reached (e.g., "PICK" or "DROP")
    
    Returns (path, explored_set) or None if no path exists.
    """
    # Priority queue for frontier nodes (cost, position, path)
    frontier = [(0, start, [])]
    explored = set()

    while frontier:
        cost, current_pos, path = heapq.heappop(frontier)

        if current_pos in explored:
            continue
        
        explored.add(current_pos)

        if current_pos == goal:
            # Found the goal; optionally add an action at the goal
            final_path = path if action_at_goal is None else path + [action_at_goal]
            return (final_path, explored)

        # Explore neighbors (N, E, S, W)
        for action in WarehouseEnv.ACTIONS[:4]:  # Only consider movement actions
            dr, dc = WarehouseEnv.MOVE_DELTAS[action]
            next_pos = (current_pos[0] + dr, current_pos[1] + dc)

            if next_pos in explored:
                continue
            if env.grid[next_pos[0]][next_pos[1]] == '#':
                continue  # Skip walls

            new_cost = cost + 1  # Uniform cost for each move
            new_path = path + [action]
            heapq.heappush(frontier, (new_cost, next_pos, new_path))

    return None  # No path found

if __name__ == "__main__":
    # Example usage
    env = WarehouseEnv()
    obs = env.reset(randomize=True)  # Randomize positions each run
    start = obs["robot_pos"]
    pickup = obs["pickup_pos"]
    dropoff = obs["dropoff_pos"]
    
    print(f"Start: {start}, Pickup: {pickup}, Dropoff: {dropoff}")
    
    result = uniform_cost_search(env, start, pickup, dropoff)
    
    if result.path is not None:
        print(f"Path found: {result.path}")
        print(f"Path length: {result.path_length}")
        print(f"Nodes expanded: {result.nodes_expanded}")
        print(f"Computation time: {result.computation_time:.6f} seconds")
    else:
        print("No path found.")