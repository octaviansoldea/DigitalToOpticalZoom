import numpy as np
from camera import Camera
from plane import Plane
from object import Sphere, Cube, Pyramid
from renderer import Renderer  # Use relative import here
import matplotlib.pyplot as plt

def main():
    # Create plane
    plane = Plane(size=10)

    # Create objects
    sphere = Sphere(position=np.array([0, 5, 0]))
    cube = Cube(position=np.array([-5, 0, 0]))
    pyramid = Pyramid(position=np.array([5, 0, 0]))

    # Create camera
    camera = Camera(position=np.array([0, -10, 0]), view_direction=np.array([0, 1, 0]))

    # Render scene
    renderer = Renderer()
    renderer.render(plane, [sphere, cube, pyramid], camera)
    plt.savefig('scene.png')  # Save the plot to a file instead of displaying it

if __name__ == "__main__":
    main()