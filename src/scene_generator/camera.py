import numpy as np

class Camera:
    def __init__(self, position, view_direction, up_vector=np.array([0, 1, 0])):
        self.position = position
        self.view_direction = view_direction
        self.up_vector = up_vector