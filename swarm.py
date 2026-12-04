import numpy as np
from drone import Drone

class Swarm:
    def __init__(self, num_drones, dim=2):
        self.dim = dim
        self.drones = [
            Drone(dim=dim)
            for _ in range(num_drones)
        ]
        self.step_count = 0
        self.avoidance_events = 0
        self.time_to_target = None
        self.target_reached_threshold = 6.0

    def update(self, obstacles, target=None, weights=None):
        self.step_count += 1
        
        # Track previous avoidance states to count discrete events
        prev_avoiding = [drone.in_avoidance for drone in self.drones]
        
        # Update each drone
        for i, drone in enumerate(self.drones):
            drone.update(self.drones, obstacles, target=target, weights=weights)
            
            # Check if avoidance started
            if drone.in_avoidance and not prev_avoiding[i]:
                self.avoidance_events += 1
                
        # Check target convergence (time-to-target)
        if target is not None and self.time_to_target is None:
            center = self.get_center_of_mass()
            dist_to_target = np.linalg.norm(center - np.array(target))
            if dist_to_target < self.target_reached_threshold:
                self.time_to_target = self.step_count

    def reset(self, num_drones=None, dim=None):
        if num_drones is None:
            num_drones = len(self.drones)
        if dim is not None:
            self.dim = dim
            
        self.drones = [
            Drone(dim=self.dim)
            for _ in range(num_drones)
        ]
        self.step_count = 0
        self.avoidance_events = 0
        self.time_to_target = None

    def get_positions(self):
        return np.array([drone.position for drone in self.drones])

    def get_velocities(self):
        return np.array([drone.velocity for drone in self.drones])

    def get_center_of_mass(self):
        positions = self.get_positions()
        return np.mean(positions, axis=0)

    # Metric calculations
    def get_cohesion_index(self):
        """Calculate the average distance of drones from the center of mass."""
        if not self.drones:
            return 0.0
        positions = self.get_positions()
        center = self.get_center_of_mass()
        distances = np.linalg.norm(positions - center, axis=1)
        return float(np.mean(distances))

    def get_average_path_length(self):
        """Calculate the average path length traversed by the swarm."""
        if not self.drones:
            return 0.0
        total_dist = sum(drone.total_distance_traveled for drone in self.drones)
        return total_dist / len(self.drones)

    def get_collision_count(self):
        """Count drones colliding with obstacles."""
        return sum(1 for drone in self.drones if drone.collided)

    def get_collision_rate(self):
        """Get current collision rate as a fraction."""
        if not self.drones:
            return 0.0
        return self.get_collision_count() / len(self.drones)