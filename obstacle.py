import matplotlib.patches as patches
import numpy as np

class Obstacle:
    def __init__(self, x, y, width, height, z=0.0, depth=0.0, label="Obstacle"):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.z = z
        self.depth = depth
        self.label = label

    def get_closest_point(self, position):
        """
        Calculate the closest point on the obstacle bounding box to the drone's position.
        Works for both 2D and 3D position vectors.
        """
        closest_x = max(self.x, min(position[0], self.x + self.width))
        closest_y = max(self.y, min(position[1], self.y + self.height))
        
        if len(position) == 3:
            closest_z = max(self.z, min(position[2], self.z + self.depth))
            return np.array([closest_x, closest_y, closest_z])
        else:
            return np.array([closest_x, closest_y])

    def draw_2d(self, ax, color="gray", alpha=0.15):
        """Draw obstacle in 2D Matplotlib axis with transparent fill and solid border."""
        # Translucent filled background
        rect_fill = patches.Rectangle(
            (self.x, self.y),
            self.width,
            self.height,
            facecolor=color,
            alpha=alpha,
            linewidth=0,
            fill=True
        )
        ax.add_patch(rect_fill)
        
        # Solid border outline
        rect_border = patches.Rectangle(
            (self.x, self.y),
            self.width,
            self.height,
            fill=False,
            edgecolor=color,
            linewidth=2.0,
            alpha=0.8,
            label=self.label
        )
        ax.add_patch(rect_border)

    def draw_3d(self, ax, color="gray", alpha=0.15):
        """Draw obstacle as a 3D box in Matplotlib 3D axis with translucent faces."""
        ax.bar3d(
            [self.x], [self.y], [self.z],
            [self.width], [self.height], [self.depth],
            color=color,
            edgecolor=color,
            alpha=alpha
        )

    def draw(self, ax):
        """Backward compatibility helper for 2D draw."""
        self.draw_2d(ax)