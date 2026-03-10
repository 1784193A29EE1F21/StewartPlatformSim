# reward.py
import numpy as np
from scipy.spatial.transform import Rotation


def compute_reward_and_done(
    model,
    data,
    action,
    platform_radius=0.8,
    top_surface_offset=0.1,
    max_tilt_deg=30.0,
    ball_radius=0.03,
    k_center=3.0,
    k_progress=0.4,
    k_action=0.4,
    k_vel=0.8,
    k_time=0.02,
    k_still=2.0,
    still_xy=0.05,
    still_vel=0.05,
    fall_penalty=-6.0,
    prev_rel_xy=None,
    ball_vel=None,
):
    top = model.get_link("top")
    ball = model.get_link("ball")

    top_pose = top.get_pose(data)
    ball_pose = ball.get_pose(data)

    top_pos = np.array(top_pose[0:3], dtype=float)
    ball_pos = np.array(ball_pose[0:3], dtype=float)

    quat_xyzw = np.array(top_pose[3:7], dtype=float)
    if not np.isfinite(quat_xyzw).all() or np.linalg.norm(quat_xyzw) < 1e-6:
        quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    rot_world_to_top = Rotation.from_quat(quat_xyzw)
    rel = rot_world_to_top.inv().apply(ball_pos - top_pos)

    rel_xy = float(np.linalg.norm(rel[0:2]))
    rel_z = float(rel[2])

    roll, pitch, _ = rot_world_to_top.as_euler("xyz", degrees=True)
    tilt = max(abs(roll), abs(pitch))
    if tilt > max_tilt_deg:
        penalty = -10.0 - 0.2 * (tilt - max_tilt_deg)
        return penalty, True, {"reason": "tilt_limit", "tilt_deg": tilt}

    top_surface_z = float(top_pos[2] + top_surface_offset)
    fall_z = float(top_pos[2] - np.sin(np.deg2rad(30.0)) * platform_radius)
    if (rel_xy > platform_radius) or (ball_pos[2] < fall_z):
        return fall_penalty, True, {
            "reason": "ball_fallen",
            "ball_z": float(ball_pos[2]),
            "fall_z": fall_z,
            "rel_xy": rel_xy,
            "rel_z": rel_z,
        }

    center_score = 1.0 - np.clip(rel_xy / platform_radius, 0.0, 1.0)
    reward = k_center * (center_score ** 2)

    if prev_rel_xy is not None:
        reward += k_progress * float(prev_rel_xy - rel_xy)

    action = np.asarray(action, dtype=float)
    action_mag = float(np.mean(np.abs(action)))
    reward -= k_action * action_mag

    if ball_vel is not None:
        ball_vel = np.asarray(ball_vel, dtype=float)
        vel_mag = float(np.linalg.norm(ball_vel))
        reward -= k_vel * vel_mag

    reward -= k_time

    if (rel_xy <= still_xy) and (ball_vel is not None) and (vel_mag <= still_vel):
        reward += k_still
        return reward, True, {
            "reason": "still_success",
            "rel_xy": rel_xy,
            "rel_z": rel_z,
            "top_surface_z": top_surface_z,
            "center_score": center_score,
            "action_mag": action_mag,
            "ball_vel": ball_vel,
        }

    return reward, False, {
        "reason": "ok",
        "rel_xy": rel_xy,
        "rel_z": rel_z,
        "top_surface_z": top_surface_z,
        "center_score": center_score,
        "action_mag": action_mag,
        "ball_vel": ball_vel,
    }
