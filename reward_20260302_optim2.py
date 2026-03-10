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
    k_center=3.2,
    k_progress=0.10,
    k_action=0.18,
    k_action_delta=0.09,
    k_vel=0.9,
    k_time=0.03,
    k_still=6.0,
    k_slow=1.2,
    k_center_bonus=0.2,
    k_tilt=0.015,
    k_unstable=0.45,
    progress_clip=0.03,
    still_xy=0.05,
    still_vel=0.05,
    slow_vel=None,
    still_top_ang=0.25,
    k_top_ang=0.12,
    fall_penalty=-6.0,
    prev_rel_xy=None,
    ball_vel=None,
    top_ang_vel=None,
    action_delta=None,
):
    # Minimal reward design:
    # 1) stay near center
    # 2) reduce ball planar speed
    # 3) stillness bonus
    # 4) fall penalty
    # Keep function signature for compatibility with env/train code.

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
    top_surface_z = float(top_pos[2] + top_surface_offset)

    # Terminal: ball falls from platform area.
    fall_z = float(top_pos[2] - np.sin(np.deg2rad(30.0)) * platform_radius)
    if (rel_xy > platform_radius) or (ball_pos[2] < fall_z):
        terms = {
            "center": 0.0,
            "velocity_xy": 0.0,
            "still_bonus": 0.0,
            "terminal": float(fall_penalty),
            "total": float(fall_penalty),
        }
        return float(fall_penalty), True, {
            "reason": "ball_fallen",
            "ball_z": float(ball_pos[2]),
            "fall_z": fall_z,
            "rel_xy": rel_xy,
            "rel_z": rel_z,
            "ball_vel": ball_vel,
            "top_ang_vel": top_ang_vel,
            "reward_terms": terms,
        }

    radius_safe = max(float(platform_radius), 1e-6)
    center_score = 1.0 - np.clip(rel_xy / radius_safe, 0.0, 1.0)
    term_center = float(k_center * (center_score ** 2))

    vel_xy_mag = None
    if ball_vel is not None:
        v = np.asarray(ball_vel, dtype=float)
        vel_xy_mag = float(np.linalg.norm(v[0:2]))
    term_velocity_xy = -float(k_vel * vel_xy_mag) if vel_xy_mag is not None else 0.0

    reward = term_center + term_velocity_xy
    term_still_bonus = 0.0

    # Simple still success: center + low planar speed.
    if (vel_xy_mag is not None) and (rel_xy <= still_xy) and (vel_xy_mag <= still_vel):
        term_still_bonus = float(k_still)
        reward += term_still_bonus
        terms = {
            "center": term_center,
            "velocity_xy": term_velocity_xy,
            "still_bonus": term_still_bonus,
            "terminal": 0.0,
            "total": float(reward),
        }
        return float(reward), True, {
            "reason": "still_success",
            "rel_xy": rel_xy,
            "rel_z": rel_z,
            "top_surface_z": top_surface_z,
            "center_score": center_score,
            "vel_xy": vel_xy_mag,
            "ball_vel": ball_vel,
            "top_ang_vel": top_ang_vel,
            "reward_terms": terms,
        }

    terms = {
        "center": term_center,
        "velocity_xy": term_velocity_xy,
        "still_bonus": term_still_bonus,
        "terminal": 0.0,
        "total": float(reward),
    }
    return float(reward), False, {
        "reason": "ok",
        "rel_xy": rel_xy,
        "rel_z": rel_z,
        "top_surface_z": top_surface_z,
        "center_score": center_score,
        "vel_xy": vel_xy_mag,
        "ball_vel": ball_vel,
        "top_ang_vel": top_ang_vel,
        "reward_terms": terms,
    }
