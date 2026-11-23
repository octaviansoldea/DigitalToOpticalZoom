# utils/estimate_camera_poses.py

import numpy as np

def estimate_camera_poses(transforms, focal_length=1000.0, pixel_scale=0.001):
    """
    Estimate simple 3D camera poses (rotation + translation) from 2D warp matrices.

    Args:
        transforms: list of 2x3 or 3x3 affine/homography matrices from stack_frames()
        focal_length: assumed camera focal length in pixels
        pixel_scale: scale factor to convert pixel shifts into 3D distance units

    Returns:
        poses: list of dicts, each containing:
            - R: 3x3 rotation matrix
            - t: 3x1 translation vector
            - cam_center: 3D position of the camera center
    """

    poses = []
    cur_R = np.eye(3)
    cur_t = np.zeros((3, 1))

    for i, M in enumerate(transforms):
        # Ensure matrix is 3x3
        if M.shape == (2, 3):
            M = np.vstack([M, [0, 0, 1]])

        dx = M[0, 2] * pixel_scale
        dy = M[1, 2] * pixel_scale
        dtheta = np.arctan2(M[0, 1], M[0, 0])  # rotation in image plane

        # Small rotation about Y and X axes (simulate parallax)
        Ry = np.array([
            [np.cos(dtheta), 0, np.sin(dtheta)],
            [0, 1, 0],
            [-np.sin(dtheta), 0, np.cos(dtheta)]
        ])

        R = Ry @ cur_R
        t = cur_t + np.array([[dx], [dy], [0.05]])  # small forward movement

        poses.append({
            "R": R,
            "t": t,
            "cam_center": -R.T @ t
        })

        cur_R, cur_t = R, t

    return poses
