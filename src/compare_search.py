# Import the warehouse environment class
from warehouse_env import WarehouseEnv
# Import the Uniform Cost Search algorithm function
from ucs_pathfinder import uniform_cost_search
# Import the A* algorithm function
from astar_pathfinder import a_star
# Import matplotlib for creating visualizations/plots
import matplotlib.pyplot as plt
# Import pandas for data manipulation and DataFrames
import pandas as pd
# Import numpy for numerical operations (though not heavily used here)
import numpy as np

# Set the number of episodes/trials to run for the comparison
num_episodes = 10
# Initialize a dictionary to store results from each algorithm run
# Each list will accumulate values as we run the algorithms
results = {
    'episode': [],        # Track which episode number
    'algorithm': [],      # Track which algorithm (UCS or A*)
    'path_length': [],    # Store the length of the found path
    'nodes_expanded': [], # Store how many nodes were explored
    'frontier_size': [],  # Store the maximum frontier size during search
    'computation_time': [] # Store how long the search took
}

# Print a message indicating we're about to run episodes
print(f"Running {num_episodes} episodes...\n")

# Loop through each episode (test run)
for i in range(num_episodes):
    # Create a new warehouse environment for this episode
    env = WarehouseEnv()
    # Reset the environment to a random state and get the initial observation
    obs = env.reset(randomize=True)  # randomize=True means random positions
    # Extract the robot's starting position from the observation
    start = obs["robot_pos"]
    # Extract the pickup location from the observation
    pickup = obs["pickup_pos"]
    # Extract the dropoff location from the observation
    dropoff = obs["dropoff_pos"]
    
    # Print the episode number and positions for tracking
    print(f"Episode {i+1}/{num_episodes}")
    print(f"  Start: {start}, Pickup: {pickup}, Dropoff: {dropoff}")
    
    # Check if we found valid pickup and dropoff locations
    if pickup is None or dropoff is None:
        # If not, skip this episode and print error message
        print("  Error: Could not find pickup or dropoff location in grid.")
        continue
    
    # Run the Uniform Cost Search algorithm on this environment
    ucs_result = uniform_cost_search(env, start, pickup, dropoff)
    # Check if UCS found a valid path
    if ucs_result.path is not None:
        # Print detailed statistics about the UCS result
        print(f"  UCS - Path length: {ucs_result.path_length}, Nodes expanded: {ucs_result.nodes_expanded}, "
              f"Frontier size: {ucs_result.max_frontier_size}, Time: {ucs_result.computation_time:.6f}s")
        # Append episode number to results
        results['episode'].append(i + 1)
        # Record that this data is from UCS
        results['algorithm'].append('UCS')
        # Record the path length
        results['path_length'].append(ucs_result.path_length)
        # Record the number of nodes expanded during search
        results['nodes_expanded'].append(ucs_result.nodes_expanded)
        # Record the maximum frontier size
        results['frontier_size'].append(ucs_result.max_frontier_size)
        # Record the computation time
        results['computation_time'].append(ucs_result.computation_time)
    else:
        # If no path found, print message
        print("  UCS - No path found")
    
    # Run the A* algorithm on the same environment
    astar_result = a_star(env, start, pickup, dropoff)
    # Check if A* found a valid path
    if astar_result['path'] is not None:
        # Print detailed statistics about the A* result
        print(f"  A*  - Path length: {astar_result['path_length']}, Nodes expanded: {astar_result['nodes_expanded']}, "
              f"Frontier size: {astar_result['max_frontier_size']}, Time: {astar_result['computation_time']:.6f}s")
        # Append episode number to results
        results['episode'].append(i + 1)
        # Record that this data is from A*
        results['algorithm'].append('A*')
        # Record the path length
        results['path_length'].append(astar_result['path_length'])
        # Record the number of nodes expanded during search
        results['nodes_expanded'].append(astar_result['nodes_expanded'])
        # Record the maximum frontier size
        results['frontier_size'].append(astar_result['max_frontier_size'])
        # Record the computation time
        results['computation_time'].append(astar_result['computation_time'])
    else:
        # If no path found, print message
        print("  A*  - No path found")
    
    # Print a blank line for readability
    print()

# Create a pandas DataFrame from the results dictionary for easier analysis
df = pd.DataFrame(results)

# Print a visual separator for the output
print("\n" + "="*70)
# Print the section header
print("SUMMARY STATISTICS")
# Print another visual separator
print("="*70 + "\n")

# Group the data by algorithm and calculate aggregate statistics
# For each metric, we calculate: mean, standard deviation, minimum, and maximum
stats = df.groupby('algorithm')[['path_length', 'nodes_expanded', 'frontier_size', 'computation_time']].agg([
    'mean', 'std', 'min', 'max'
]).round(4)  # Round to 4 decimal places for readability

# Print the statistics table
print(stats)
# Print a blank line
print()

# Create a figure with 2x2 subplots for visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# ===== PLOT 1: Mean Nodes Expanded =====
# Get reference to the first subplot (top-left)
ax = axes[0, 0]
# Calculate the mean nodes expanded for each algorithm
mean_nodes = df.groupby('algorithm')['nodes_expanded'].mean()
# Create a bar chart with specific colors
bars = ax.bar(mean_nodes.index, mean_nodes.values, color=['#1f77b4', '#ff7f0e'])
# Label the y-axis
ax.set_ylabel('Mean Nodes Expanded', fontsize=11)
# Set the title for this plot
ax.set_title('Mean Nodes Expanded by Algorithm', fontsize=12, fontweight='bold')
# Add a light grid in the background for readability
ax.grid(axis='y', alpha=0.3)
# Add value labels on top of each bar
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1f}', ha='center', va='bottom', fontsize=10)

# ===== PLOT 2: Mean Frontier Size =====
# Get reference to the top-right subplot
ax = axes[0, 1]
# Calculate the mean frontier size for each algorithm
mean_frontier = df.groupby('algorithm')['frontier_size'].mean()
# Create a bar chart
bars = ax.bar(mean_frontier.index, mean_frontier.values, color=['#1f77b4', '#ff7f0e'])
# Label the y-axis
ax.set_ylabel('Mean Frontier Size', fontsize=11)
# Set the title for this plot
ax.set_title('Mean Frontier Size by Algorithm', fontsize=12, fontweight='bold')
# Add a light grid in the background
ax.grid(axis='y', alpha=0.3)
# Add value labels on top of each bar
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1f}', ha='center', va='bottom', fontsize=10)

# ===== PLOT 3: Mean Computation Time =====
# Get reference to the bottom-left subplot
ax = axes[1, 0]
# Calculate the mean computation time for each algorithm
mean_time = df.groupby('algorithm')['computation_time'].mean()
# Create a bar chart
bars = ax.bar(mean_time.index, mean_time.values, color=['#1f77b4', '#ff7f0e'])
# Label the y-axis
ax.set_ylabel('Mean Computation Time (seconds)', fontsize=11)
# Set the title for this plot
ax.set_title('Mean Computation Time by Algorithm', fontsize=12, fontweight='bold')
# Add a light grid in the background
ax.grid(axis='y', alpha=0.3)
# Add value labels on top of each bar
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.6f}', ha='center', va='bottom', fontsize=9)

# ===== PLOT 4: Nodes Expanded Across Episodes =====
# Get reference to the bottom-right subplot
ax = axes[1, 1]
# Loop through each unique algorithm in the dataframe
for algo in df['algorithm'].unique():
    # Filter the dataframe to get only rows for this algorithm
    algo_data = df[df['algorithm'] == algo]
    # Plot a line showing nodes expanded per episode for this algorithm
    ax.plot(algo_data['episode'], algo_data['nodes_expanded'], marker='o', label=algo, linewidth=2)
# Label the x-axis
ax.set_xlabel('Episode', fontsize=11)
# Label the y-axis
ax.set_ylabel('Nodes Expanded', fontsize=11)
# Set the title for this plot
ax.set_title('Nodes Expanded Across Episodes', fontsize=12, fontweight='bold')
# Add a legend to distinguish between algorithms
ax.legend(fontsize=10)
# Add a light grid in the background
ax.grid(True, alpha=0.3)

# Adjust spacing between subplots to avoid overlap
plt.tight_layout()
# Save the figure to a file
plt.savefig('search_comparison.png', dpi=300, bbox_inches='tight')
# Print confirmation message
print("Saved visualization to 'search_comparison.png'")
# Display the figure on screen
plt.show()

# Print another visual separator
print("\n" + "="*70)
# Print the section header for detailed results
print("DETAILED RESULTS TABLE")
# Print another visual separator
print("="*70 + "\n")
# Create a copy of the dataframe for display
summary_df = df.copy()
# Round all numeric values to 4 decimal places
summary_df = summary_df.round(4)
# Print the dataframe as a formatted table without the index column
print(summary_df.to_string(index=False))
# Print a final blank line
print()


    