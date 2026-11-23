# utils/visualize_camera_poses.py

import plotly.graph_objects as go
import numpy as np

def visualize_camera_poses(poses, output_path="camera_poses.html"):
    fig = go.Figure()

    # Draw coordinate axes
    axis_len = 0.2
    origin = np.zeros(3)
    axes = np.eye(3) * axis_len
    colors = ['red', 'green', 'blue']
    labels = ['X', 'Y', 'Z']

    for i in range(3):
        fig.add_trace(go.Scatter3d(
            x=[origin[0], axes[i, 0]],
            y=[origin[1], axes[i, 1]],
            z=[origin[2], axes[i, 2]],
            mode='lines+text',
            line=dict(color=colors[i], width=5),
            text=[None, labels[i]],
            textposition="top center",
            name=f"{labels[i]} axis"
        ))

    # Draw each camera
    for i, pose in enumerate(poses):
        R = pose["R"]
        t = pose["t"].flatten()
        cam_center = pose["cam_center"].flatten()

        # Define camera direction vectors
        forward = R[:, 2] * 0.1
        up = R[:, 1] * 0.05

        # Camera body (cone)
        fig.add_trace(go.Cone(
            x=[cam_center[0]],
            y=[cam_center[1]],
            z=[cam_center[2]],
            u=[forward[0]],
            v=[forward[1]],
            w=[forward[2]],
            colorscale='Viridis',
            sizemode='absolute',
            sizeref=0.05,
            anchor='tip',
            showscale=False,
            name=f"Camera {i}"
        ))

        # Camera up vector
        fig.add_trace(go.Scatter3d(
            x=[cam_center[0], cam_center[0] + up[0]],
            y=[cam_center[1], cam_center[1] + up[1]],
            z=[cam_center[2], cam_center[2] + up[2]],
            mode='lines',
            line=dict(color='orange', width=3),
            name=f"Camera {i} Up"
        ))

    fig.update_layout(
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data'
        ),
        title="Estimated Camera Poses",
        showlegend=False
    )

    fig.write_html(output_path)
    print(f"✅ 3D camera poses visualization saved to {output_path}")
