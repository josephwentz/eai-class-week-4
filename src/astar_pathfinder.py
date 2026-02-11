# Import the type hints needed for function signatures
from typing import Dict, List, Optional, Tuple
# Import the time module to measure computation time
import time
# Import heapq for priority queue operations (min-heap)
import heapq

# Import the warehouse environment class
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
      - 'max_frontier_size': Maximum size of the frontier during search
    """
    
    # Record the starting time to measure total computation time
    start_time = time.time()
    # Initialize counter for nodes explored across both phases
    nodes_expanded = 0
    # Initialize tracker for maximum frontier size across both phases
    max_frontier_size = 0
    
    # First phase: A* from start to pickup location
    # Call the helper function to search from start to pickup
    path_to_pickup = _a_star_phase(env, start, pickup, start_time)
    # Add the nodes expanded in this phase to the total
    nodes_expanded += path_to_pickup['nodes_expanded']
    # Update the maximum frontier size seen so far
    max_frontier_size = max(max_frontier_size, path_to_pickup['max_frontier_size'])
    
    # Check if we found a path to the pickup location
    if path_to_pickup['path'] is None:
        # No path to pickup found, so the search fails
        # Calculate elapsed time since the start
        elapsed = time.time() - start_time
        # Return a failure result
        return {
            'path': None,
            'nodes_expanded': nodes_expanded,
            'path_length': 0,
            'computation_time': elapsed,
            'max_frontier_size': max_frontier_size
        }
    
    # Second phase: A* from pickup to dropoff
    # Call the helper function to search from pickup to dropoff
    path_to_dropoff = _a_star_phase(env, pickup, dropoff, start_time)
    # Add the nodes expanded in this phase to the total
    nodes_expanded += path_to_dropoff['nodes_expanded']
    # Update the maximum frontier size seen so far
    max_frontier_size = max(max_frontier_size, path_to_dropoff['max_frontier_size'])
    
    # Check if we found a path from pickup to dropoff
    if path_to_dropoff['path'] is None:
        # No path from pickup to dropoff found, so the search fails
        # Calculate elapsed time since the start
        elapsed = time.time() - start_time
        # Return a failure result
        return {
            'path': None,
            'nodes_expanded': nodes_expanded,
            'path_length': 0,
            'computation_time': elapsed,
            'max_frontier_size': max_frontier_size
        }
    
    # Both phases succeeded, now combine the paths
    # Concatenate the path to pickup, the PICK action, path to dropoff, and DROP action
    full_path = path_to_pickup['path'] + ['PICK'] + path_to_dropoff['path'] + ['DROP']
    # Calculate the total elapsed time
    elapsed = time.time() - start_time
    
    # Return the successful result with all statistics
    return {
        'path': full_path,
        'nodes_expanded': nodes_expanded,
        'path_length': len(full_path),
        'computation_time': elapsed,
        'max_frontier_size': max_frontier_size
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
      - 'max_frontier_size': Maximum size of the frontier during this phase
    """
    
    # frontier stores tuples of (f_score, unique_counter, position, path)
    # We use a counter to break ties in the heap (when f_scores are equal)
    
    # Calculate the heuristic value (h) for the start node: Manhattan distance to goal
    h_start = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
    # Calculate f_score for start: f = g + h, where g=0 (no moves yet)
    f_start = 0 + h_start
    
    # Initialize the frontier with the start node
    frontier = [(f_start, 0, start, [])]
    # Initialize the explored set (nodes we've already expanded)
    explored = set()
    
    # Dictionary to track the best (lowest) cost found to reach each node
    # This helps us avoid adding nodes to the frontier with worse paths
    best_cost = {start: 0}
    
    # Counter for breaking ties in the priority queue (ensures consistent ordering)
    counter = 1
    # Count of how many nodes we've expanded
    nodes_expanded = 0
    # Track the maximum frontier size during this search phase
    max_frontier_size = 1
    
    # Main A* search loop: continue while there are nodes to explore
    while frontier:
        # Pop the node with the lowest f_score from the frontier (min-heap)
        f_score, _, current_pos, path = heapq.heappop(frontier)
        
        # If we've already explored this position, skip it
        if current_pos in explored:
            continue
        
        # Mark this node as explored
        explored.add(current_pos)
        # Increment the count of nodes we've expanded
        nodes_expanded += 1
        
        # Check if we reached the goal position
        if current_pos == goal:
            # Return success with the path found
            return {
                'path': path,
                'nodes_expanded': nodes_expanded,
                'max_frontier_size': max_frontier_size
            }
        
        # Current cost from start to this node (g_score)
        # Since each move costs 1, g = length of the path
        g_current = len(path)
        
        # Expand neighbors: try moving in all 4 cardinal directions (N, E, S, W)
        for action in ['N', 'E', 'S', 'W']:
            # Get the row and column deltas for this action
            dr, dc = WarehouseEnv.MOVE_DELTAS[action]
            # Calculate the new row and column position
            nr, nc = current_pos[0] + dr, current_pos[1] + dc
            # Create a tuple for the new position
            next_pos = (nr, nc)
            
            # Skip if already explored or if it's a wall
            if next_pos in explored or env._is_wall(nr, nc):
                continue
            
            # Calculate cost to reach next_pos through current path (g_next)
            g_next = g_current + 1
            
            # Only add to frontier if we haven't found a better path to this node
            if next_pos not in best_cost or g_next < best_cost[next_pos]:
                # Update the best cost found to this node
                best_cost[next_pos] = g_next
                
                # Calculate heuristic: Manhattan distance to goal
                h = abs(next_pos[0] - goal[0]) + abs(next_pos[1] - goal[1])
                
                # Calculate f_score: total estimated cost (g + h)
                f = g_next + h
                
                # Create the new path by appending this action
                new_path = path + [action]
                # Add this node to the frontier with its f_score
                heapq.heappush(frontier, (f, counter, next_pos, new_path))
                # Increment the counter for the next node (for tie-breaking)
                counter += 1
        
        # Track the maximum frontier size reached during this phase
        max_frontier_size = max(max_frontier_size, len(frontier))
    
    # No path found: frontier is empty and we never reached the goal
    return {
        'path': None,
        'nodes_expanded': nodes_expanded,
        'max_frontier_size': max_frontier_size
    }

# Main execution block: runs only if this file is executed directly
if __name__ == "__main__":
    # Create a new warehouse environment
    env = WarehouseEnv()
    # Reset the environment and get the initial observation with random positions
    obs = env.reset(randomize=True)
    # Extract the robot's starting position from the observation
    start = obs["robot_pos"]
    # Extract the pickup location from the observation
    pickup = obs["pickup_pos"]
    # Extract the dropoff location from the observation
    dropoff = obs["dropoff_pos"]
    
    # Print the problem setup
    print(f"Start: {start}, Pickup: {pickup}, Dropoff: {dropoff}")
    # Print the initial grid state
    print(f"\nGrid:\n{env.render()}\n")
    
    # Check if we have valid pickup and dropoff locations
    if pickup is None or dropoff is None:
        # Print error message if locations are missing
        print("Error: Could not find pickup or dropoff location in grid.")
    else:
        # Run A* search
        result = a_star(env, start, pickup, dropoff)
        
        # Check if a path was found
        if result['path'] is not None:
            # Print success message
            print(f"Path found!")
            # Print the sequence of actions
            print(f"  Actions: {result['path']}")
            # Print the total number of actions in the path
            print(f"  Path length: {result['path_length']}")
            # Print the number of nodes explored during search
            print(f"  Nodes expanded: {result['nodes_expanded']}")
            # Print the time taken to compute the path
            print(f"  Computation time: {result['computation_time']:.6f} seconds")
        else:
            # Print failure message
            print("No path found.")