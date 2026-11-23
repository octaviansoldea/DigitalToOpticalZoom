import numpy as np

class Plane:
    def __init__(self, size=10, texture=None):
        self.size = size
        self.texture = texture
        self.vertices = np.array([
            [-size/2, -size/2, 0],
            [size/2, -size/2, 0],
            [size/2, size/2, 0],
            [-size/2, size/2, 0]
        ])
