# Version 1
# import os
# import numpy as np
# import plotly.graph_objects as go
# import cv2

# def visualize_3d(frames_dir, transforms, output_path):
#     camera_centers = [(0, 0, 0)]  # Start with the reference image at the origin
#     image_planes = []

#     for i, warp_matrix in enumerate(transforms):
#         # Compute the camera center in 3D (translation components)
#         tx, ty = warp_matrix[0, 2], warp_matrix[1, 2]
#         camera_centers.append((tx, ty, 0))

#         # Add the image plane (projected in 3D)
#         img_path = os.path.join(frames_dir, sorted(os.listdir(frames_dir))[i + 1])
#         img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#         h, w = img.shape[:2]
#         x, y = np.meshgrid(np.linspace(tx, tx + w, w), np.linspace(ty, ty + h, h))
#         z = np.zeros_like(x)
#         image_planes.append((x, y, z, img))

#     # Create a 3D plot
#     fig = go.Figure()

#     # Add camera centers
#     xs, ys, zs = zip(*camera_centers)
#     fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode='markers', marker=dict(size=5, color='red'), name='Camera Centers'))

#     # Add image planes
#     for i, (x, y, z, img) in enumerate(image_planes):
#         fig.add_trace(go.Surface(z=z, x=x, y=y, surfacecolor=img, colorscale='gray', showscale=False, name=f'Image {i+1}'))

#     # Set plot layout
#     fig.update_layout(scene=dict(
#         xaxis_title='X',
#         yaxis_title='Y',
#         zaxis_title='Z',
#     ), title="3D Visualization of Images and Camera Centers")

#     # Save the plot as an HTML file
#     fig.write_html(output_path)
#     print(f"3D visualization saved to: {output_path}")

#     # Show the plot
#     fig.show()

######################################################################################
# Version 2
# import os
# import numpy as np
# import cv2
# import plotly.graph_objects as go


# def visualize_3d(frames_dir, transforms, output_path, focal_length=800.0, scale=1.0):
#     """
#     Visualize images and camera poses in 3D.

#     Parameters
#     ----------
#     frames_dir : str
#         Path to directory with image frames.
#     transforms : list of (R, t)
#         Each element is a tuple (R, t), where:
#             R : 3x3 numpy array (rotation matrix) or Rodrigues/flat vector
#             t : (3,) numpy array (translation vector)
#     output_path : str
#         Path to save the HTML visualization.
#     focal_length : float
#         Focal length (in same units as translation, e.g., pixels).
#     scale : float
#         Optional scaling factor for camera positions.
#     """

#     fig = go.Figure()

#     # Get all images in sorted order
#     image_files = sorted([
#         f for f in os.listdir(frames_dir)
#         if f.lower().endswith(('.png', '.jpg', '.jpeg'))
#     ])

#     for i, (R, t) in enumerate(transforms):
#         if i >= len(image_files):
#             break

#         # --- Ensure correct shapes ---
#         R = np.asarray(R, dtype=float)
#         t = np.asarray(t, dtype=float).reshape(-1)  # flatten

#         # Handle possible R formats
#         if R.shape == (3,):
#             # Rodrigues vector -> rotation matrix
#             R, _ = cv2.Rodrigues(R)
#         elif R.size == 9:
#             R = R.reshape(3, 3)
#         else:
#             raise ValueError(f"Invalid rotation format for R: {R.shape}")

#         if R.shape != (3, 3):
#             raise ValueError(f"Rotation R must be 3x3, got {R.shape}")
#         if t.size != 3:
#             raise ValueError(f"Translation t must have 3 elements, got {t.shape}")

#         img_path = os.path.join(frames_dir, image_files[i])
#         img = cv2.imread(img_path)
#         if img is None:
#             print(f"⚠️ Warning: cannot read {img_path}")
#             continue
#         img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#         h, w = img.shape[:2]

#         # --- Camera center in world coordinates ---
#         C = -R.T @ t.reshape(3, 1)
#         C = C.flatten()

#         # --- Image corners in camera coordinates (centered on optical axis) ---
#         corners_cam = np.array([
#             [-w / 2, -h / 2, focal_length],
#             [ w / 2, -h / 2, focal_length],
#             [ w / 2,  h / 2, focal_length],
#             [-w / 2,  h / 2, focal_length]
#         ])

#         # --- Transform corners into world coordinates ---
#         corners_world = (R.T @ corners_cam.T).T + C.reshape(1, 3)

#         # Scale world positions for visualization
#         C *= scale
#         corners_world *= scale

#         # --- Plot camera frustum lines (from camera center to image corners) ---
#         for j in range(4):
#             k = (j + 1) % 4
#             # Lines from center to corners
#             fig.add_trace(go.Scatter3d(
#                 x=[C[0], corners_world[j, 0]],
#                 y=[C[1], corners_world[j, 1]],
#                 z=[C[2], corners_world[j, 2]],
#                 mode='lines',
#                 line=dict(color='red', width=2),
#                 showlegend=False
#             ))
#             # Lines connecting corners
#             fig.add_trace(go.Scatter3d(
#                 x=[corners_world[j, 0], corners_world[k, 0]],
#                 y=[corners_world[j, 1], corners_world[k, 1]],
#                 z=[corners_world[j, 2], corners_world[k, 2]],
#                 mode='lines',
#                 line=dict(color='gray', width=1),
#                 showlegend=False
#             ))

#         # --- Mark camera center ---
#         fig.add_trace(go.Scatter3d(
#             x=[C[0]], y=[C[1]], z=[C[2]],
#             mode='markers',
#             marker=dict(color='blue', size=4),
#             name=f"Camera {i}"
#         ))

#         # --- Add a small pyramid mesh for visual camera orientation ---
#         tip_length = focal_length * 0.2 * scale
#         pyramid_cam = np.array([
#             [0, 0, 0],
#             [-w / 6, -h / 6, tip_length],
#             [ w / 6, -h / 6, tip_length],
#             [ w / 6,  h / 6, tip_length],
#             [-w / 6,  h / 6, tip_length]
#         ])
#         pyramid_world = (R.T @ pyramid_cam.T).T + C.reshape(1, 3)
#         pyramid_faces = [
#             [0, 1, 2], [0, 2, 3],
#             [0, 3, 4], [0, 4, 1]
#         ]
#         fig.add_trace(go.Mesh3d(
#             x=pyramid_world[:, 0],
#             y=pyramid_world[:, 1],
#             z=pyramid_world[:, 2],
#             i=[f[0] for f in pyramid_faces],
#             j=[f[1] for f in pyramid_faces],
#             k=[f[2] for f in pyramid_faces],
#             color='blue',
#             opacity=0.3,
#             name=f"Camera mesh {i}",
#             showlegend=False
#         ))

#         # --- Add image plane as a semi-transparent surface ---
#         img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(float) / 255.0
#         opacity = 0.6

#         x = np.array([[corners_world[0, 0], corners_world[1, 0]],
#                       [corners_world[3, 0], corners_world[2, 0]]])
#         y = np.array([[corners_world[0, 1], corners_world[1, 1]],
#                       [corners_world[3, 1], corners_world[2, 1]]])
#         z = np.array([[corners_world[0, 2], corners_world[1, 2]],
#                       [corners_world[3, 2], corners_world[2, 2]]])

#         fig.add_trace(go.Surface(
#             x=x, y=y, z=z,
#             surfacecolor=img_gray,
#             colorscale='gray',
#             cmin=0, cmax=1,
#             opacity=opacity,
#             showscale=False,
#             name=f"Image {i}"
#         ))

#     # --- Final scene setup ---
#     fig.update_layout(
#         scene=dict(
#             aspectmode='data',
#             xaxis_title='X',
#             yaxis_title='Y',
#             zaxis_title='Z'
#         ),
#         title="3D Camera & Image Visualization",
#         showlegend=True
#     )

#     # --- Save and show ---
#     fig.write_html(output_path)
#     print(f"✅ 3D visualization saved to {output_path}")
#     fig.show()
######################################################################################

import os
import numpy as np
import cv2
import plotly.graph_objects as go


def visualize_3d(frames_dir, transforms, output_path, focal_length=800.0, scale=1.0):
    """
    Visualize images and camera poses in 3D (with image planes, cameras, and axes).
    """

    fig = go.Figure()

    # === World coordinate axes ===
    axis_len = focal_length * 1.5 * scale
    origin = np.array([0, 0, 0])
    axes = {
        'X': ([origin[0], axis_len], [origin[1], origin[1]], [origin[2], origin[2]], 'red'),
        'Y': ([origin[0], origin[0]], [origin[1], axis_len], [origin[2], origin[2]], 'green'),
        'Z': ([origin[0], origin[0]], [origin[1], origin[1]], [origin[2], axis_len], 'blue'),
    }
    for name, (xs, ys, zs, color) in axes.items():
        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode='lines+text',
            text=[None, name],
            textposition='top center',
            line=dict(color=color, width=6),
            showlegend=False
        ))

    # === Load image files ===
    image_files = sorted([
        f for f in os.listdir(frames_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])

    for i, (R, t) in enumerate(transforms):
        if i >= len(image_files):
            break

        R = np.asarray(R, dtype=float)
        t = np.asarray(t, dtype=float).reshape(-1)

        # Handle possible rotation formats
        if R.shape == (3,):
            R, _ = cv2.Rodrigues(R)
        elif R.size == 9:
            R = R.reshape(3, 3)
        if R.shape != (3, 3):
            raise ValueError(f"Rotation R must be 3x3, got {R.shape}")
        if t.size != 3:
            raise ValueError(f"Translation t must have 3 elements, got {t.shape}")

        # Load image
        img_path = os.path.join(frames_dir, image_files[i])
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️ Warning: cannot read {img_path}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        # === Compute world-space camera center ===
        C = -R.T @ t.reshape(3, 1)
        C = C.flatten() * scale

        # === Image plane corners in camera coordinates ===
        corners_cam = np.array([
            [-w / 2, -h / 2, focal_length],
            [ w / 2, -h / 2, focal_length],
            [ w / 2,  h / 2, focal_length],
            [-w / 2,  h / 2, focal_length]
        ])
        # Transform to world coordinates
        corners_world = (R.T @ corners_cam.T).T + C.reshape(1, 3)
        corners_world *= scale

        # === Draw camera frustum ===
        for j in range(4):
            k = (j + 1) % 4
            # Lines from camera to corners
            fig.add_trace(go.Scatter3d(
                x=[C[0], corners_world[j, 0]],
                y=[C[1], corners_world[j, 1]],
                z=[C[2], corners_world[j, 2]],
                mode='lines',
                line=dict(color='red', width=2),
                showlegend=False
            ))
            # Lines connecting corners
            fig.add_trace(go.Scatter3d(
                x=[corners_world[j, 0], corners_world[k, 0]],
                y=[corners_world[j, 1], corners_world[k, 1]],
                z=[corners_world[j, 2], corners_world[k, 2]],
                mode='lines',
                line=dict(color='gray', width=1),
                showlegend=False
            ))

        # === Camera orientation vectors ===
        up_vec = R.T @ np.array([0, -1, 0]) * (focal_length * 0.3 * scale)
        fwd_vec = R.T @ np.array([0, 0, 1]) * (focal_length * 0.5 * scale)

        fig.add_trace(go.Scatter3d(
            x=[C[0], C[0] + up_vec[0]],
            y=[C[1], C[1] + up_vec[1]],
            z=[C[2], C[2] + up_vec[2]],
            mode='lines+text',
            text=[None, "up"],
            line=dict(color='green', width=4),
            showlegend=False
        ))
        fig.add_trace(go.Scatter3d(
            x=[C[0], C[0] + fwd_vec[0]],
            y=[C[1], C[1] + fwd_vec[1]],
            z=[C[2], C[2] + fwd_vec[2]],
            mode='lines+text',
            text=[None, "fwd"],
            line=dict(color='blue', width=4),
            showlegend=False
        ))

        # === Camera center marker ===
        fig.add_trace(go.Scatter3d(
            x=[C[0]], y=[C[1]], z=[C[2]],
            mode='markers+text',
            text=[f"Cam {i}"],
            textposition='top center',
            marker=dict(color='blue', size=4),
            name=f"Camera {i}"
        ))

        # === Image plane with texture ===
        img_resized = cv2.resize(img, (50, 50))  # reduce resolution for speed
        img_gray = np.mean(img_resized.astype(float) / 255.0, axis=2)

        # Define grid over the 4 corners
        X = np.array([[corners_world[0, 0], corners_world[1, 0]],
                      [corners_world[3, 0], corners_world[2, 0]]])
        Y = np.array([[corners_world[0, 1], corners_world[1, 1]],
                      [corners_world[3, 1], corners_world[2, 1]]])
        Z = np.array([[corners_world[0, 2], corners_world[1, 2]],
                      [corners_world[3, 2], corners_world[2, 2]]])

        fig.add_trace(go.Surface(
            x=X, y=Y, z=Z,
            surfacecolor=img_gray,
            colorscale='gray',
            cmin=0, cmax=1,
            opacity=0.9,
            showscale=False,
            name=f"Image {i}"
        ))

    # === Scene layout ===
    fig.update_layout(
        scene=dict(
            aspectmode='data',
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            xaxis=dict(showbackground=True),
            yaxis=dict(showbackground=True),
            zaxis=dict(showbackground=True)
        ),
        title="3D Cameras, Images, and Axes Visualization",
        showlegend=True
    )

    fig.write_html(output_path)
    print(f"✅ 3D visualization saved to {output_path}")
    fig.show()
