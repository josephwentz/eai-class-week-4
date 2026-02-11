"""Visualize UCS pathfinder results using warehouse_vis."""

# Import the warehouse environment class
from warehouse_env import WarehouseEnv
# Import the Uniform Cost Search algorithm
from ucs_pathfinder import uniform_cost_search
# Import visualization functions to display the results
from warehouse_vis import replay_animation, save_frames_to_svg


def visualize_ucs_solution(randomize: bool = True, use_animation: bool = True):
    """Run UCS search and visualize the solution.
    
    Args:
        randomize: Whether to randomize pickup/dropoff positions
        use_animation: If True, show interactive animation; if False, save SVG frames
    """
    # Create a new warehouse environment
    env = WarehouseEnv()
    # Reset the environment and get the initial observation
    obs = env.reset(randomize=randomize)
    # Extract the robot's starting position
    start = obs["robot_pos"]
    # Extract the pickup location
    pickup = obs["pickup_pos"]
    # Extract the dropoff location
    dropoff = obs["dropoff_pos"]
    
    # Print the problem setup
    print(f"Start: {start}, Pickup: {pickup}, Dropoff: {dropoff}")
    
    # Run the Uniform Cost Search algorithm
    result = uniform_cost_search(env, start, pickup, dropoff)
    
    # Check if a path was found
    if result.path is None:
        # Print failure message and exit if no path exists
        print("No path found.")
        return
    
    # Print search statistics
    print(f"Path found: {result.path}")
    print(f"Path length: {result.path_length}")
    print(f"Nodes expanded: {result.nodes_expanded}")
    print(f"Computation time: {result.computation_time:.6f} seconds")
    
    # Record frames as the robot follows the path
    # Start with the initial grid state
    frames = [env.render_grid()]
    # Dictionary to store metrics for each step
    metrics = {
        "rewards": [],           # Reward received at each step
        "battery": [env.state.battery],  # Battery level at each step
        "dist_pickup": [],       # Distance to pickup at each step
        "dist_dropoff": [],      # Distance to dropoff at each step
    }
    
    # Flag to track whether the item has been picked up
    has_pickup = False
    # Execute each action in the path
    for action in result.path:
        # Step the environment with the action
        obs, reward, terminated, truncated, info = env.step(action)
        # Add the new grid frame
        frames.append(env.render_grid())
        # Record the reward from this action
        metrics["rewards"].append(reward)
        # Record the battery level after this action
        metrics["battery"].append(env.state.battery)
        
        # Calculate Manhattan distance to pickup (if not yet picked up)
        if not has_pickup:
            # Get the robot's current position
            r, c = env.state.robot_pos
            # Get the pickup location
            pr, pc = pickup
            # Calculate Manhattan distance
            dist_to_pickup = abs(r - pr) + abs(c - pc)
            # Add to metrics
            metrics["dist_pickup"].append(dist_to_pickup)
        else:
            # If already picked up, distance to pickup is 0
            metrics["dist_pickup"].append(0)
        
        # Calculate Manhattan distance to dropoff
        # Get the robot's current position
        r, c = env.state.robot_pos
        # Get the dropoff location
        dr, dc = dropoff
        # Calculate Manhattan distance
        dist_to_dropoff = abs(r - dr) + abs(c - dc)
        # Add to metrics
        metrics["dist_dropoff"].append(dist_to_dropoff)
        
        # Track if we've picked up the item
        if env.state.has_item:
            # Set flag to True after pickup
            has_pickup = True
    
    # Print the number of frames collected
    print(f"\nTotal frames recorded: {len(frames)}")
    
    # Check which visualization mode to use
    if use_animation:
        # Show interactive animation on screen
        print("Launching animation (Space to pause/play, arrows to step)...")
        # Call the animation function with the frames and metrics
        replay_animation(frames, metrics=metrics, interval_ms=300)
    else:
        # Save frames as SVG files to disk
        output_dir = "ucs_frames"
        print(f"Saving frames to {output_dir}/...")
        # Call the SVG saving function
        save_frames_to_svg(frames, output_dir)
        # Confirm saving is complete
        print(f"Done! View the SVG files in the {output_dir}/ directory.")


# Main execution block: runs only if this file is executed directly
if __name__ == "__main__":
    # Import sys for command-line argument parsing
    import sys
    
    # Check command-line arguments
    # Default to using animation
    use_animation = True
    # Default to randomizing positions
    randomize = True
    
    # Check if there are command-line arguments
    if len(sys.argv) > 1:
        # If "--svg" flag is present, save SVG instead of showing animation
        if sys.argv[1] == "--svg":
            use_animation = False
        # If "--no-randomize" flag is present, use fixed positions
        if "--no-randomize" in sys.argv:
            randomize = False
    
    # Run the visualization with the specified settings
    visualize_ucs_solution(randomize=randomize, use_animation=use_animation)
