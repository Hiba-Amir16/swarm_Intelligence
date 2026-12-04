import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

from obstacle import Obstacle
from swarm import Swarm

# Set up matplotlib figure
fig, ax = plt.subplots(figsize=(7, 7))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_aspect('equal')

# Initialize target, obstacles and swarm
target = np.array([85.0, 85.0])

obstacles = [
    Obstacle(30, 40, 12, 20, label="Red Zone Tower"),
    Obstacle(65, 15, 15, 15, label="Blue Zone Warehouse"),
]

swarm = Swarm(35, dim=2)

# Draw static obstacles and goals
for obstacle in obstacles:
    color = "tomato" if "red" in obstacle.label.lower() else "royalblue" if "blue" in obstacle.label.lower() else "gray"
    obstacle.draw_2d(ax, color=color)

ax.plot(target[0], target[1], 'r*', markersize=15, label='Target Spot', zorder=5)

# Initialize scatter representation of swarm
positions = swarm.get_positions()
colors = ['#38bdf8'] * len(swarm.drones)
scatter = ax.scatter(
    positions[:, 0],
    positions[:, 1],
    marker="^",
    s=85,
    c=colors,
    edgecolors="black",
    linewidths=0.5,
    zorder=4
)

# Standard flocking weights configuration
weights = {
    'separation': 0.15,
    'alignment': 0.05,
    'cohesion': 0.02,
    'goal': 0.08,
    'obstacle': 0.45,
    'sep_dist': 8.0,
    'neigh_dist': 20.0,
    'obs_dist': 12.0,
    'speed_limit': 2.2
}

def update(frame):
    # Tick swarm physics step
    swarm.update(obstacles, target=target, weights=weights)
    
    # Update scatter positions
    scatter.set_offsets(swarm.get_positions())
    
    # Dynamic color mapping for telemetry overlay:
    # Sky blue = normal cruising, Amber = avoiding obstacle, Crimson = collision contact
    current_colors = []
    for d in swarm.drones:
        if d.collided:
            current_colors.append('#ef4444')
        elif d.in_avoidance:
            current_colors.append('#f59e0b')
        else:
            current_colors.append('#38bdf8')
            
    scatter.set_color(current_colors)
    return scatter,

# Create animation loop
ani = animation.FuncAnimation(
    fig,
    update,
    interval=45,
    blit=True,
    cache_frame_data=False
)

plt.title("Autonomous Drone Swarm Simulation (2D Local Live Feed)", fontsize=12, fontweight='bold')
ax.set_xlabel("X Coordinate")
ax.set_ylabel("Y Coordinate")
ax.grid(True, linestyle=":", alpha=0.4)

# Deduplicate legend items to avoid clutter
handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
if by_label:
    ax.legend(by_label.values(), by_label.keys(), loc='upper left')

fig.tight_layout()
plt.show()