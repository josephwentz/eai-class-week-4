"""
Visualization script for A* pathfinding in the warehouse environment.

Uses the A* pathfinder to find the optimal path, executes it in the environment,
and visualizes the results using either interactive animation or SVG frames.
"""

# Import Path for filesystem operations (though not heavily used)
from pathlib import Path
# Import the warehouse environment class
from warehouse_env import WarehouseEnv
# Import the A* search algorithm
from astar_pathfinder import a_star
# Import visualization functions to display the results
from warehouse_vis import replay_animation, save_frames_to_svg


def visualize_astar_solution(
    randomize: bool = True,
    save_svg: bool = False,
    svg_output_dir: str = "astar_frames",
) -> None:
    """
    Find an A* solution and visualize it.
    
    Args:
        randomize: Whether to randomize pickup/dropoff positions
        save_svg: Whether to save frames as SVG files in addition to animation
        svg_output_dir: Directory to save SVG frames
    """
    
    # Initialize the warehouse environment
    env = WarehouseEnv()
    # Reset the environment and get initial observation with randomized positions
    obs = env.reset(randomize=randomize)
    
    # Extract the robot's starting position
    start = obs["robot_pos"]
    # Extract the pickup location
    pickup = obs["pickup_pos"]
    # Extract the dropoff location
    dropoff = obs["dropoff_pos"]
    
    # Print the starting configuration
    print(f"Start: {start}")
    print(f"Pickup: {pickup}")
    print(f"Dropoff: {dropoff}")
    # Print the initial grid state (ASCII visualization)
    print(f"\nInitial grid:\n{env.render()}\n")
    
    # Check if we have valid positions (in case environment generation fails)
    if pickup is None or dropoff is None:
        # Print error and exit if positions are invalid
        print("Error: Could not find pickup or dropoff location in grid.")
        return
    
    # Run A* search to find the optimal path
    print("Running A* search...")
    result = a_star(env, start, pickup, dropoff)
    
    # Check if a path was found
    if result['path'] is None:
        # Print failure message and exit if no path exists
        print("No path found!")
        return
    
    # Print search statistics
    print(f"Path found in {result['computation_time']:.6f} seconds")
    print(f"  Path length: {result['path_length']}")
    print(f"  Nodes expanded: {result['nodes_expanded']}")
    print(f"  Actions: {result['path']}\n")
    
    # Execute the path and collect frames and metrics for visualization
    # NOTE: We continue from the current state, do NOT reset again
    print("Executing path and collecting frames...")
    # List to store frames (ASCII grids) at each step
    frames = []
    # List to store reward values at each step
    rewards = []
    # List to store battery levels at each step
    battery_levels = []
    # List to store distance to pickup at each step
    dist_to_pickup = []
    # List to store distance to dropoff at each step
    dist_to_dropoff = []
    
    # Start from current observation (already at correct random state)
    # Add the initial grid frame
    frames.append(env.render_grid())
    
    # Track metrics at the start
    # Get the robot's current position from observation
    robot_pos = obs["robot_pos"]
    # Check if the robot already has an item (should be False at start)
    has_item = obs["has_item"]
    # Add the initial battery level
    battery_levels.append(obs["battery"])
    # Add initial reward (0 before any action)
    rewards.append(0.0)
    
    # Helper function to calculate Manhattan distance between two positions
    def manhattan(pos1, pos2):
        # Return 0 if either position is None
        if pos1 is None or pos2 is None:
            return 0
        # Manhattan distance = |x1-x2| + |y1-y2|
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    # Determine the initial goal (either pickup or dropoff depending on state)
    current_goal = pickup if not has_item else dropoff
    # Calculate initial distance to pickup
    dist_to_pickup.append(manhattan(robot_pos, pickup))
    # Calculate initial distance to dropoff
    dist_to_dropoff.append(manhattan(robot_pos, dropoff))
    
    # Execute each action in the path
    for action in result['path']:
        # Step the environment with the action and get the result
        obs, reward, terminated, truncated, info = env.step(action)
        # Add the new grid frame
        frames.append(env.render_grid())
        # Record the reward received from this action
        rewards.append(reward)
        # Record the battery level after this action
        battery_levels.append(obs["battery"])
        
        # Update robot state from the new observation
        robot_pos = obs["robot_pos"]
        has_item = obs["has_item"]
        # Calculate distance to pickup after this action
        dist_to_pickup.append(manhattan(robot_pos, pickup))
        # Calculate distance to dropoff after this action
        dist_to_dropoff.append(manhattan(robot_pos, dropoff))
        
        # Check if the episode has terminated successfully
        if terminated:
            # Print success message with the final reward
            print(f"Task completed! (reward: {reward})")
            break
        # Check if the episode was truncated (max steps reached)
        if truncated:
            # Print truncation message with step count
            print(f"Episode truncated after {obs['steps']} steps")
            break
    
    # Print the number of frames collected
    print(f"Collected {len(frames)} frames\n")
    
    # Prepare a dictionary of metrics for the visualization
    metrics = {
        "rewards": rewards,
        "battery": battery_levels,
        "dist_pickup": dist_to_pickup,
        "dist_dropoff": dist_to_dropoff,
    }
    
    # Save frames as SVG files if requested
    if save_svg:
        # Print status message
        print(f"Saving frames to {svg_output_dir}...")
        # Call the visualization function to save SVG frames
        save_frames_to_svg(frames, svg_output_dir, dpi=120)
        # Confirm saving is complete
        print(f"Frames saved to {svg_output_dir}\n")
    
    # Display interactive animation on screen
    print("Starting interactive animation...")
    print("Controls: Space = play/pause, Left/Right arrow = step through frames")
    # Call the animation function to show interactive visualization
    replay_animation(frames, metrics=metrics, interval_ms=150, speed=1.0)


# Main execution block: runs only if this file is executed directly
if __name__ == "__main__":
    # Run the visualization with randomized positions and without saving SVG
    # (set save_svg=True if you want to also save SVG frames to disk)
    visualize_astar_solution(randomize=True, save_svg=False, svg_output_dir="astar_frames")
