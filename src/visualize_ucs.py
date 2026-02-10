"""Visualize UCS pathfinder results using warehouse_vis."""

from warehouse_env import WarehouseEnv
from ucs_pathfinder import uniform_cost_search
from warehouse_vis import replay_animation, save_frames_to_svg


def visualize_ucs_solution(randomize: bool = True, use_animation: bool = True):
    """Run UCS search and visualize the solution.
    
    Args:
        randomize: Whether to randomize pickup/dropoff positions
        use_animation: If True, show interactive animation; if False, save SVG frames
    """
    # Create environment and run UCS
    env = WarehouseEnv()
    obs = env.reset(randomize=randomize)
    start = obs["robot_pos"]
    pickup = obs["pickup_pos"]
    dropoff = obs["dropoff_pos"]
    
    print(f"Start: {start}, Pickup: {pickup}, Dropoff: {dropoff}")
    
    result = uniform_cost_search(env, start, pickup, dropoff)
    
    if result.path is None:
        print("No path found.")
        return
    
    print(f"Path found: {result.path}")
    print(f"Path length: {result.path_length}")
    print(f"Nodes expanded: {result.nodes_expanded}")
    print(f"Computation time: {result.computation_time:.6f} seconds")
    
    # Record frames as the robot follows the path
    frames = [env.render_grid()]
    metrics = {
        "rewards": [],
        "battery": [env.state.battery],
        "dist_pickup": [],
        "dist_dropoff": [],
    }
    
    has_pickup = False
    for action in result.path:
        obs, reward, terminated, truncated, info = env.step(action)
        frames.append(env.render_grid())
        metrics["rewards"].append(reward)
        metrics["battery"].append(env.state.battery)
        
        # Calculate Manhattan distance to pickup (if not yet picked up)
        if not has_pickup:
            r, c = env.state.robot_pos
            pr, pc = pickup
            dist_to_pickup = abs(r - pr) + abs(c - pc)
            metrics["dist_pickup"].append(dist_to_pickup)
        else:
            metrics["dist_pickup"].append(0)
        
        # Calculate Manhattan distance to dropoff
        r, c = env.state.robot_pos
        dr, dc = dropoff
        dist_to_dropoff = abs(r - dr) + abs(c - dc)
        metrics["dist_dropoff"].append(dist_to_dropoff)
        
        # Track if we've picked up the item
        if env.state.has_item:
            has_pickup = True
    
    print(f"\nTotal frames recorded: {len(frames)}")
    
    if use_animation:
        # Show interactive animation
        print("Launching animation (Space to pause/play, arrows to step)...")
        replay_animation(frames, metrics=metrics, interval_ms=300)
    else:
        # Save frames as SVG files
        output_dir = "ucs_frames"
        print(f"Saving frames to {output_dir}/...")
        save_frames_to_svg(frames, output_dir)
        print(f"Done! View the SVG files in the {output_dir}/ directory.")


if __name__ == "__main__":
    import sys
    
    # Check command-line arguments
    use_animation = True
    randomize = True
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "--svg":
            use_animation = False
        if "--no-randomize" in sys.argv:
            randomize = False
    
    visualize_ucs_solution(randomize=randomize, use_animation=use_animation)
