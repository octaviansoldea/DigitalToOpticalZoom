import numpy as np

class Sphere:
    def __init__(self, position):
        self.position = position
        self.radius = 1.0

class Cube:
    def __init__(self, position):
        self.position = position
        self.size = 2.0

class Pyramid:
    def __init__(self, position):
        self.position = position
        self.base_size = 2.0