from typing import Dict, List, Optional, Tuple
import time
import heapq

from warehouse_env import WarehouseEnv

def a_star(env: Optional[WarehouseEnv],
           start: Tuple[int, int],
           pickup: Tuple[int, int],
           dropoff: Tuple[int, int]) -> Dict[str, object]:
    """
    Perform A* search to find the optimal path from start to pickup to dropoff.
    
    Uses Manhattan distance as the heuristic function.
    
    Returns a dict with:
      - 'path': List of action strings (or None if no path found)
      - 'nodes_expanded': Number of nodes explored
      - 'path_length': Length of the final path
      - 'computation_time': Time taken in seconds
    """
    
    start_time = time.time()
    nodes_expanded = 0
    
    # First phase: A* from start to pickup location
    path_to_pickup = _a_star_phase(env, start, pickup, start_time)
    nodes_expanded += path_to_pickup['nodes_expanded']
    
    if path_to_pickup['path'] is None:
        # No path to pickup found
        elapsed = time.time() - start_time
        return {
            'path': None,
            'nodes_expanded': nodes_expanded,
            'path_length': 0,
            'computation_time': elapsed
        }
    
    # Second phase: A* from pickup to dropoff
    # The start position for phase 2 is where we ended in phase 1
    path_to_dropoff = _a_star_phase(env, pickup, dropoff, start_time)
    nodes_expanded += path_to_dropoff['nodes_expanded']
    
    if path_to_dropoff['path'] is None:
        # No path from pickup to dropoff found
        elapsed = time.time() - start_time
        return {
            'path': None,
            'nodes_expanded': nodes_expanded,
            'path_length': 0,
            'computation_time': elapsed
        }
    
    # Combine paths: go to pickup, pick up item, go to dropoff
    full_path = path_to_pickup['path'] + ['PICK'] + path_to_dropoff['path'] + ['DROP']
    elapsed = time.time() - start_time
    
    return {
        'path': full_path,
        'nodes_expanded': nodes_expanded,
        'path_length': len(full_path),
        'computation_time': elapsed
    }


def _a_star_phase(env: Optional[WarehouseEnv],
                  start: Tuple[int, int],
                  goal: Tuple[int, int],
                  global_start_time: float) -> Dict[str, object]:
    """
    Helper function to run A* search for a single phase (start -> goal).
    
    Returns a dict with:
      - 'path': List of movement action strings (or None if no path found)
      - 'nodes_expanded': Number of nodes explored in this phase
    """
    
    # frontier stores tuples of (f_score, unique_counter, position, path)
    # We use a counter to break ties in the heap
    
    # Calculate initial heuristic: h for start node is manhattan distance to goal
    h_start = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
    f_start = 0 + h_start  # g=0 for start, h=heuristic
    
    frontier = [(f_start, 0, start, [])]
    explored = set()
    
    # Track the best cost (g-score) found to each node to avoid re-adding with worse paths
    best_cost = {start: 0}
    
    counter = 1
    nodes_expanded = 0
    
    while frontier:
        f_score, _, current_pos, path = heapq.heappop(frontier)
        
        # If we've already explored this position, skip it
        if current_pos in explored:
            continue
        
        explored.add(current_pos)
        nodes_expanded += 1
        
        # Check if we reached the goal
        if current_pos == goal:
            return {
                'path': path,
                'nodes_expanded': nodes_expanded
            }
        
        # Current cost from start to this node
        g_current = len(path)
        
        # Expand neighbors: try all 4 cardinal directions
        for action in ['N', 'E', 'S', 'W']:
            dr, dc = WarehouseEnv.MOVE_DELTAS[action]
            nr, nc = current_pos[0] + dr, current_pos[1] + dc
            next_pos = (nr, nc)
            
            # Skip if already explored or if it's a wall
            if next_pos in explored or env._is_wall(nr, nc):
                continue
            
            # Calculate cost to reach next_pos through current path
            g_next = g_current + 1
            
            # Only add to frontier if we haven't found a better path to this node
            if next_pos not in best_cost or g_next < best_cost[next_pos]:
                best_cost[next_pos] = g_next
                
                # Calculate h: Manhattan distance to goal
                h = abs(next_pos[0] - goal[0]) + abs(next_pos[1] - goal[1])
                
                # Calculate f: total estimated cost
                f = g_next + h
                
                new_path = path + [action]
                heapq.heappush(frontier, (f, counter, next_pos, new_path))
                counter += 1
    
    # No path found
    return {
        'path': None,
        'nodes_expanded': nodes_expanded
    }

if __name__ == "__main__":
    # Example usage
    env = WarehouseEnv()
    obs = env.reset(randomize=True)  # Randomize positions each run
    start = obs["robot_pos"]
    pickup = obs["pickup_pos"]
    dropoff = obs["dropoff_pos"]
    
    print(f"Start: {start}, Pickup: {pickup}, Dropoff: {dropoff}")
    print(f"\nGrid:\n{env.render()}\n")
    
    if pickup is None or dropoff is None:
        print("Error: Could not find pickup or dropoff location in grid.")
    else:
        result = a_star(env, start, pickup, dropoff)
        
        if result['path'] is not None:
            print(f"Path found!")
            print(f"  Actions: {result['path']}")
            print(f"  Path length: {result['path_length']}")
            print(f"  Nodes expanded: {result['nodes_expanded']}")
            print(f"  Computation time: {result['computation_time']:.6f} seconds")
        else:
            print("No path found.")