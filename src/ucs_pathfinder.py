# Import dataclass decorator for creating simple data container classes
from dataclasses import dataclass
# Import type hints for function signatures
from typing import Dict, List, Optional, Tuple
# Import heapq for priority queue (min-heap) operations
import heapq
# Import time module to measure computation time
import time

# Import the warehouse environment class
from warehouse_env import WarehouseEnv

@dataclass
class SearchResult:
    """Result from UCS search with path and statistics."""
    # The sequence of actions that form the path (or None if no path found)
    path: Optional[List[str]]
    # Count of how many nodes were expanded during the search
    nodes_expanded: int
    # Total number of actions in the complete path
    path_length: int
    # Total time in seconds taken to perform the search
    computation_time: float
    # Maximum size of the frontier during the search
    max_frontier_size: int

def uniform_cost_search(env: WarehouseEnv, 
                        start: Tuple[int, int], 
                        pickup: Tuple[int, int], 
                        dropoff: Tuple[int, int]) -> SearchResult:
    """Perform Uniform Cost Search to find the lowest-cost path from start 
    to goal.

    Returns a SearchResult containing the path, nodes expanded, path length, 
    and computation time.
    Two-phase search: first from start to pickup (with PICK), then from 
    pickup to dropoff (with DROP).
    """
    # Record the start time to measure total computation time
    start_time = time.time()
    
    # Phase 1: Search from start to pickup, then PICK
    # Call the helper function to search from start to pickup location
    result_phase1 = _ucs_phase(env, start, pickup, action_at_goal="PICK")
    # Initialize counter for nodes expanded in phase 1
    nodes_expanded_phase1 = 0
    # Initialize tracker for maximum frontier size
    max_frontier_size = 0
    
    # Check if phase 1 search returned None (no path found)
    if result_phase1 is None:
        # Calculate the elapsed time
        computation_time = time.time() - start_time
        # Return a failure result
        return SearchResult(
            path=None,
            nodes_expanded=nodes_expanded_phase1,
            path_length=0,
            computation_time=computation_time,
            max_frontier_size=0
        )
    
    # Unpack the results from phase 1
    # path1 is the list of actions to reach pickup
    # explored1 is the set of nodes we explored
    # frontier_size1 is the maximum frontier size in phase 1
    path1, explored1, frontier_size1 = result_phase1
    # Count the nodes expanded as the size of the explored set
    nodes_expanded_phase1 = len(explored1)
    # Update the maximum frontier size
    max_frontier_size = frontier_size1
    
    # Phase 2: Search from pickup to dropoff, then DROP
    # Call the helper function to search from pickup to dropoff location
    result_phase2 = _ucs_phase(env, pickup, dropoff, action_at_goal="DROP")
    # Initialize counter for nodes expanded in phase 2
    nodes_expanded_phase2 = 0
    
    # Check if phase 2 search returned None (no path found)
    if result_phase2 is None:
        # Calculate the elapsed time
        computation_time = time.time() - start_time
        # Return a failure result (no path from pickup to dropoff)
        return SearchResult(
            path=None,
            nodes_expanded=nodes_expanded_phase1 + nodes_expanded_phase2,
            path_length=0,
            computation_time=computation_time,
            max_frontier_size=max_frontier_size
        )
    
    # Unpack the results from phase 2
    # path2 is the list of actions to reach dropoff
    # explored2 is the set of nodes we explored
    # frontier_size2 is the maximum frontier size in phase 2
    path2, explored2, frontier_size2 = result_phase2
    # Count the nodes expanded as the size of the explored set
    nodes_expanded_phase2 = len(explored2)
    # Update the maximum frontier size with phase 2's maximum
    max_frontier_size = max(max_frontier_size, frontier_size2)
    # Combine paths from both phases
    full_path = path1 + path2
    
    # Calculate the total elapsed time
    computation_time = time.time() - start_time
    # Return the successful result with all statistics
    return SearchResult(
        path=full_path,
        nodes_expanded=nodes_expanded_phase1 + nodes_expanded_phase2,
        path_length=len(full_path),
        computation_time=computation_time,
        max_frontier_size=max_frontier_size
    )


def _ucs_phase(env: WarehouseEnv, 
               start: Tuple[int, int], 
               goal: Tuple[int, int], 
               action_at_goal: Optional[str] = None) -> Optional[Tuple[List[str], set, int]]:
    """Helper function: UCS from start to goal position.
    
    Args:
        env: The warehouse environment
        start: Starting position
        goal: Goal position
        action_at_goal: If provided, append this action when goal is reached (e.g., "PICK" or "DROP")
    
    Returns (path, explored_set, max_frontier_size) or None if no path exists.
    """
    # Priority queue for frontier nodes: stores (cost, position, path)
    # Cost is the cumulative cost of movement (1 per step in uniform cost search)
    frontier = [(0, start, [])]
    # Set to track which nodes we've already expanded
    explored = set()
    # Track the maximum size of the frontier during the search
    max_frontier_size = 1

    # Main UCS loop: continue while there are nodes to explore
    while frontier:
        # Pop the node with the lowest cost from the frontier (min-heap property)
        cost, current_pos, path = heapq.heappop(frontier)

        # Check if we've already explored this position
        if current_pos in explored:
            # Skip it if we have (already processed)
            continue
        
        # Mark this position as explored
        explored.add(current_pos)

        # Check if we reached the goal position
        if current_pos == goal:
            # Create the final path, optionally appending an action at the goal
            final_path = path if action_at_goal is None else path + [action_at_goal]
            # Return success with the path, explored nodes, and max frontier size
            return (final_path, explored, max_frontier_size)

        # Expand neighbors: try moving in all 4 cardinal directions (N, E, S, W)
        for action in WarehouseEnv.ACTIONS[:4]:  # Only movement actions (not PICK, DROP, WAIT)
            # Get the row and column deltas for this action
            dr, dc = WarehouseEnv.MOVE_DELTAS[action]
            # Calculate the new position by adding deltas
            next_pos = (current_pos[0] + dr, current_pos[1] + dc)

            # Skip if we've already explored this position
            if next_pos in explored:
                continue
            # Skip if the next position is a wall (obstacle)
            if env.grid[next_pos[0]][next_pos[1]] == '#':
                continue  # Skip walls

            # Calculate the cost to reach the next position
            # In uniform cost search, each step costs 1 (or same uniform cost)
            new_cost = cost + 1
            # Create the new path by appending this action
            new_path = path + [action]
            # Add the new node to the frontier with its cost
            heapq.heappush(frontier, (new_cost, next_pos, new_path))
        
        # Track the maximum frontier size reached during this phase
        max_frontier_size = max(max_frontier_size, len(frontier))

    # No path found: frontier became empty without reaching the goal
    return None

# Main execution block: runs only if this file is executed directly
if __name__ == "__main__":
    # Create a new warehouse environment
    env = WarehouseEnv()
    # Reset the environment and get the initial observation with random positions
    obs = env.reset(randomize=True)
    # Extract the robot's starting position
    start = obs["robot_pos"]
    # Extract the pickup location
    pickup = obs["pickup_pos"]
    # Extract the dropoff location
    dropoff = obs["dropoff_pos"]
    
    # Print the problem setup
    print(f"Start: {start}, Pickup: {pickup}, Dropoff: {dropoff}")
    
    # Run the uniform cost search algorithm
    result = uniform_cost_search(env, start, pickup, dropoff)
    
    # Check if a path was found
    if result.path is not None:
        # Print the path found
        print(f"Path found: {result.path}")
        # Print the total number of actions in the path
        print(f"Path length: {result.path_length}")
        # Print the number of nodes expanded during search
        print(f"Nodes expanded: {result.nodes_expanded}")
        # Print the time taken to compute the path
        print(f"Computation time: {result.computation_time:.6f} seconds")
    else:
        # Print failure message
        print("No path found.")