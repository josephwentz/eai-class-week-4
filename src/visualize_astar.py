"""
Visualization script for A* pathfinding in the warehouse environment.

Uses the A* pathfinder to find the optimal path, executes it in the environment,
and visualizes the results using either interactive animation or SVG frames.
"""

from pathlib import Path
from warehouse_env import WarehouseEnv
from astar_pathfinder import a_star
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
    
    # Initialize environment and reset
    env = WarehouseEnv()
    obs = env.reset(randomize=randomize)
    
    start = obs["robot_pos"]
    pickup = obs["pickup_pos"]
    dropoff = obs["dropoff_pos"]
    
    print(f"Start: {start}")
    print(f"Pickup: {pickup}")
    print(f"Dropoff: {dropoff}")
    print(f"\nInitial grid:\n{env.render()}\n")
    
    # Check if we have valid positions
    if pickup is None or dropoff is None:
        print("Error: Could not find pickup or dropoff location in grid.")
        return
    
    # Run A* search
    print("Running A* search...")
    result = a_star(env, start, pickup, dropoff)
    
    if result['path'] is None:
        print("No path found!")
        return
    
    print(f"Path found in {result['computation_time']:.6f} seconds")
    print(f"  Path length: {result['path_length']}")
    print(f"  Nodes expanded: {result['nodes_expanded']}")
    print(f"  Actions: {result['path']}\n")
    
    # Execute the path and collect frames and metrics
    print("Executing path and collecting frames...")
    frames = []
    rewards = []
    battery_levels = []
    dist_to_pickup = []
    dist_to_dropoff = []
    
    # Reset environment for execution
    obs = env.reset(randomize=False)
    frames.append(env.render_grid())
    
    # Track metrics at the start
    robot_pos = obs["robot_pos"]
    has_item = obs["has_item"]
    battery_levels.append(obs["battery"])
    rewards.append(0.0)
    
    # Manhattan distance helpers
    def manhattan(pos1, pos2):
        if pos1 is None or pos2 is None:
            return 0
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    current_goal = pickup if not has_item else dropoff
    dist_to_pickup.append(manhattan(robot_pos, pickup))
    dist_to_dropoff.append(manhattan(robot_pos, dropoff))
    
    # Execute each action
    for action in result['path']:
        obs, reward, terminated, truncated, info = env.step(action)
        frames.append(env.render_grid())
        rewards.append(reward)
        battery_levels.append(obs["battery"])
        
        robot_pos = obs["robot_pos"]
        has_item = obs["has_item"]
        dist_to_pickup.append(manhattan(robot_pos, pickup))
        dist_to_dropoff.append(manhattan(robot_pos, dropoff))
        
        if terminated:
            print(f"Task completed! (reward: {reward})")
            break
        if truncated:
            print(f"Episode truncated after {obs['steps']} steps")
            break
    
    print(f"Collected {len(frames)} frames\n")
    
    # Prepare metrics for visualization
    metrics = {
        "rewards": rewards,
        "battery": battery_levels,
        "dist_pickup": dist_to_pickup,
        "dist_dropoff": dist_to_dropoff,
    }
    
    # Save frames as SVG if requested
    if save_svg:
        print(f"Saving frames to {svg_output_dir}...")
        save_frames_to_svg(frames, svg_output_dir, dpi=120)
        print(f"Frames saved to {svg_output_dir}\n")
    
    # Display interactive animation
    print("Starting interactive animation...")
    print("Controls: Space = play/pause, ← → = step through frames")
    replay_animation(frames, metrics=metrics, interval_ms=150, speed=1.0)


if __name__ == "__main__":
    # Run with randomized environment; save SVG frames for offline viewing
    visualize_astar_solution(randomize=True, save_svg=True, svg_output_dir="astar_frames")
