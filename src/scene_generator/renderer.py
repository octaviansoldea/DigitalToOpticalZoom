import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import art3d
import numpy as np

class Renderer:
    def __init__(self):
        pass

    def render(self, plane, objects, camera):
        # Render the scene
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.set_xlim(-10, 10)
        ax.set_ylim(-10, 10)
        ax.set_zlim(-10, 10)

        # Draw plane
        vertices = np.array([
            [-plane.size/2, -plane.size/2, 0],
            [plane.size/2, -plane.size/2, 0],
            [plane.size/2, plane.size/2, 0],
            [-plane.size/2, plane.size/2, 0]
        ])

        faces = np.array([[0, 1, 2], [2, 3, 0]])

        for face in faces:
            ax.add_collection3d(art3d.Poly3DCollection([vertices[face]], facecolors='b'))

        # Draw objects
        for obj in objects:
            if hasattr(obj, 'radius'):
                vertices = np.array([
                    [obj.position[0] - obj.radius, obj.position[1] - obj.radius, obj.position[2]],
                    [obj.position[0] + obj.radius, obj.position[1] - obj.radius, obj.position[2]],
                    [obj.position[0] + obj.radius, obj.position[1] + obj.radius, obj.position[2]],
                    [obj.position[0] - obj.radius, obj.position[1] + obj.radius, obj.position[2]]
                ])

                faces = np.array([[0, 1, 2], [2, 3, 0]])

                for face in faces:
                    ax.add_collection3d(art3d.Poly3DCollection([vertices[face]], facecolors='r'))
            elif hasattr(obj, 'size'):
                vertices = np.array([
                    [obj.position[0] - obj.size/2, obj.position[1] - obj.size/2, obj.position[2]],
                    [obj.position[0] + obj.size/2, obj.position[1] - obj.size/2, obj.position[2]],
                    [obj.position[0] + obj.size/2, obj.position[1] + obj.size/2, obj.position[2]],
                    [obj.position[0] - obj.size/2, obj.position[1] + obj.size/2, obj.position[2]]
                ])

                faces = np.array([[0, 1, 2], [2, 3, 0]])

                for face in faces:
                    ax.add_collection3d(art3d.Poly3DCollection([vertices[face]], facecolors='r'))

        # Draw camera
        camera_position = np.array(camera.position)
        ax.scatter(camera_position[0], camera_position[1], camera_position[2], c='g')

        plt.show()