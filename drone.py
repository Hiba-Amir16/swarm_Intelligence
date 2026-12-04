import numpy as np

class Drone:
    def __init__(self, dim=2, position=None, velocity=None, max_speed=2.5, max_force=0.15):
        self.dim = dim
        self.max_speed = max_speed
        self.max_force = max_force
        
        if position is not None:
            self.position = np.array(position, dtype=float)
        else:
            if dim == 3:
                # 3D: X in [0, 100], Y in [0, 100], Z in [5, 60]
                self.position = np.array([
                    np.random.rand() * 100.0,
                    np.random.rand() * 100.0,
                    np.random.rand() * 55.0 + 5.0
                ])
            else:
                self.position = np.random.rand(2) * 100.0
                
        if velocity is not None:
            self.velocity = np.array(velocity, dtype=float)
        else:
            self.velocity = (np.random.rand(dim) - 0.5) * 2.0
            
        self.acceleration = np.zeros(dim)
        
        # Metrics tracking
        self.total_distance_traveled = 0.0
        self.in_avoidance = False
        self.collided = False
        
        # Trail tracking (last 20 positions)
        self.trail = []

    def apply_force(self, force):
        self.acceleration += force

    def seek(self, target):
        desired = target - self.position
        dist = np.linalg.norm(desired)
        if dist > 0.1:
            desired = (desired / dist) * self.max_speed
            steer = desired - self.velocity
            steer_mag = np.linalg.norm(steer)
            if steer_mag > self.max_force:
                steer = (steer / steer_mag) * self.max_force
            return steer
        return np.zeros(self.dim)

    def separation(self, drones, separation_dist=8.0):
        steer = np.zeros(self.dim)
        count = 0
        for other in drones:
            if other is self:
                continue
            diff = self.position - other.position
            dist = np.linalg.norm(diff)
            if 0 < dist < separation_dist:
                # Weight force inversely by distance
                steer += (diff / dist) / (dist + 0.01)
                count += 1
        if count > 0:
            steer /= count
            if np.linalg.norm(steer) > 0:
                steer = (steer / np.linalg.norm(steer)) * self.max_speed - self.velocity
                steer_mag = np.linalg.norm(steer)
                if steer_mag > self.max_force:
                    steer = (steer / steer_mag) * self.max_force
        return steer

    def alignment(self, drones, neighbor_dist=20.0):
        avg_vel = np.zeros(self.dim)
        count = 0
        for other in drones:
            if other is self:
                continue
            dist = np.linalg.norm(self.position - other.position)
            if 0 < dist < neighbor_dist:
                avg_vel += other.velocity
                count += 1
        if count > 0:
            avg_vel /= count
            vel_mag = np.linalg.norm(avg_vel)
            if vel_mag > 0:
                steer = (avg_vel / vel_mag) * self.max_speed - self.velocity
                steer_mag = np.linalg.norm(steer)
                if steer_mag > self.max_force:
                    steer = (steer / steer_mag) * self.max_force
                return steer
        return np.zeros(self.dim)

    def cohesion(self, drones, neighbor_dist=20.0):
        avg_pos = np.zeros(self.dim)
        count = 0
        for other in drones:
            if other is self:
                continue
            dist = np.linalg.norm(self.position - other.position)
            if 0 < dist < neighbor_dist:
                avg_pos += other.position
                count += 1
        if count > 0:
            avg_pos /= count
            return self.seek(avg_pos)
        return np.zeros(self.dim)

    def avoid_obstacles(self, obstacles, detection_radius=12.0):
        steer = np.zeros(self.dim)
        self.in_avoidance = False
        self.collided = False
        
        for obstacle in obstacles:
            closest_pt = obstacle.get_closest_point(self.position)
            diff = self.position - closest_pt
            dist = np.linalg.norm(diff)
            
            # Check collision
            if dist < 0.8:
                self.collided = True
            
            if dist < detection_radius:
                self.in_avoidance = True
                if dist == 0:
                    # In center of obstacle, push out randomly
                    random_dir = np.random.rand(self.dim) - 0.5
                    random_norm = np.linalg.norm(random_dir)
                    if random_norm > 0:
                        steer += (random_dir / random_norm) * self.max_speed * 2.0
                else:
                    # Steer away from closest point, stronger repulsion as dist -> 0
                    repel_strength = (detection_radius - dist) / detection_radius
                    # Nonlinear repulsion
                    force = (diff / dist) * repel_strength * self.max_speed * 2.0
                    steer += force
                    
        # Apply standard max force limitation to obstacle steer
        steer_mag = np.linalg.norm(steer)
        if steer_mag > self.max_force * 3.0: # Give obstacle avoidance higher priority
            steer = (steer / steer_mag) * (self.max_force * 3.0)
        return steer

    def update(self, drones, obstacles, target=None, weights=None):
        if weights is None:
            # Default weights
            weights = {
                'separation': 0.15,
                'alignment': 0.05,
                'cohesion': 0.02,
                'goal': 0.08,
                'obstacle': 0.4,
                'sep_dist': 8.0,
                'neigh_dist': 20.0,
                'obs_dist': 12.0
            }

        # Calculate forces
        f_sep = self.separation(drones, separation_dist=weights.get('sep_dist', 8.0))
        f_align = self.alignment(drones, neighbor_dist=weights.get('neigh_dist', 20.0))
        f_coh = self.cohesion(drones, neighbor_dist=weights.get('neigh_dist', 20.0))
        
        f_goal = np.zeros(self.dim)
        if target is not None:
            f_goal = self.seek(target)
            
        f_obs = self.avoid_obstacles(obstacles, detection_radius=weights.get('obs_dist', 12.0))

        # Apply weights and accumulate forces
        self.apply_force(f_sep * weights.get('separation', 0.15))
        self.apply_force(f_align * weights.get('alignment', 0.05))
        self.apply_force(f_coh * weights.get('cohesion', 0.02))
        self.apply_force(f_goal * weights.get('goal', 0.08))
        self.apply_force(f_obs * weights.get('obstacle', 0.4))

        # Physics integration
        self.velocity += self.acceleration
        
        # Limit speed
        speed = np.linalg.norm(self.velocity)
        limit_speed = weights.get('speed_limit', self.max_speed)
        if speed > limit_speed:
            self.velocity = (self.velocity / speed) * limit_speed
        elif speed < 0.2 and target is not None:
            # Maintain minimum velocity if goal-directed to avoid stalling
            direction = target - self.position
            dir_norm = np.linalg.norm(direction)
            if dir_norm > 0:
                self.velocity = (direction / dir_norm) * 0.5

        # Record distance
        step_dist = np.linalg.norm(self.velocity)
        self.total_distance_traveled += step_dist
        
        self.position += self.velocity
        
        # Update trail
        self.trail.append(self.position.copy())
        if len(self.trail) > 20:
            self.trail.pop(0)
        
        # Clear acceleration
        self.acceleration = np.zeros(self.dim)

        # Soft bounds boundary handling (bounce with some loss)
        for i in range(self.dim):
            limit = 100.0 if i < 2 else 80.0
            if self.position[i] < 0:
                self.position[i] = 0
                self.velocity[i] *= -0.5
            elif self.position[i] > limit:
                self.position[i] = limit
                self.velocity[i] *= -0.5