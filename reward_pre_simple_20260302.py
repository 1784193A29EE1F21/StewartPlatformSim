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
        terms = {
            "center": 0.0,
            "progress": 0.0,
            "action": 0.0,
            "action_delta": 0.0,
            "velocity": 0.0,
            "tilt": 0.0,
            "slow_bonus": 0.0,
            "center_bonus": 0.0,
            "unstable": 0.0,
            "time": 0.0,
            "top_ang": 0.0,
            "still_bonus": 0.0,
            "terminal": float(penalty),
            "total": float(penalty),
        }
        return penalty, True, {"reason": "tilt_limit", "tilt_deg": tilt, "reward_terms": terms}

    top_surface_z = float(top_pos[2] + top_surface_offset)
    fall_z = float(top_pos[2] - np.sin(np.deg2rad(30.0)) * platform_radius)
    if (rel_xy > platform_radius) or (ball_pos[2] < fall_z):
        terms = {
            "center": 0.0,
            "progress": 0.0,
            "action": 0.0,
            "action_delta": 0.0,
            "velocity": 0.0,
            "tilt": 0.0,
            "slow_bonus": 0.0,
            "center_bonus": 0.0,
            "unstable": 0.0,
            "time": 0.0,
            "top_ang": 0.0,
            "still_bonus": 0.0,
            "terminal": float(fall_penalty),
            "total": float(fall_penalty),
        }
        return fall_penalty, True, {
            "reason": "ball_fallen",
            "ball_z": float(ball_pos[2]),
            "fall_z": fall_z,
            "rel_xy": rel_xy,
            "rel_z": rel_z,
            "reward_terms": terms,
        }

    center_score = 1.0 - np.clip(rel_xy / platform_radius, 0.0, 1.0)
    term_center = float(k_center * (center_score ** 2))
    term_progress = 0.0
    term_action = 0.0
    term_action_delta = 0.0
    term_velocity = 0.0
    term_tilt = 0.0
    term_slow_bonus = 0.0
    term_center_bonus = 0.0
    term_time = -float(k_time)
    term_top_ang = 0.0
    term_still_bonus = 0.0
    term_terminal = 0.0

    if prev_rel_xy is not None:
        raw_progress = float(prev_rel_xy - rel_xy)
        clipped_progress = float(np.clip(raw_progress, -progress_clip, progress_clip))
        if rel_xy > still_xy:
            term_progress = float(k_progress * clipped_progress)

    action = np.asarray(action, dtype=float)
    action_mag = float(np.mean(np.abs(action)))
    term_action = -float(k_action * action_mag)

    delta_mag = None
    if action_delta is not None:
        action_delta = np.asarray(action_delta, dtype=float)
        delta_mag = float(np.mean(np.abs(action_delta)))
        term_action_delta = -float(k_action_delta * delta_mag)

    vel_mag = None
    if ball_vel is not None:
        ball_vel = np.asarray(ball_vel, dtype=float)
        vel_mag = float(np.linalg.norm(ball_vel))
        term_velocity = -float(k_vel * vel_mag)

    top_ang_mag = None
    if top_ang_vel is not None:
        top_ang_vel = np.asarray(top_ang_vel, dtype=float)
        top_ang_mag = float(np.linalg.norm(top_ang_vel))
        term_top_ang = -float(k_top_ang * top_ang_mag)

    tilt_ratio = float(tilt / max_tilt_deg) if max_tilt_deg > 1e-6 else 0.0
    term_tilt = -float(k_tilt * (tilt_ratio ** 2))

    # Encourage slowing down near the center.
    slow_score = 0.0
    slow_vel_ref = float(slow_vel) if slow_vel is not None else float(still_vel)
    if vel_mag is not None:
        near_center = max(0.0, 1.0 - rel_xy / max(still_xy * 2.0, 1e-6))
        slow_score = float(np.clip(1.0 - vel_mag / max(slow_vel_ref, 1e-6), 0.0, 1.0))
        term_slow_bonus = float(k_slow * near_center * slow_score)

    # Staying centered is rewarded more when the ball is also slow.
    term_center_bonus = float(k_center_bonus * center_score * slow_score)

    term_unstable = 0.0
    if vel_mag is not None and rel_xy <= still_xy * 2.0 and vel_mag > slow_vel_ref * 1.4:
        overflow = float((vel_mag / max(slow_vel_ref, 1e-6)) - 1.4)
        term_unstable = -float(k_unstable * overflow)

    reward = (
        term_center
        + term_progress
        + term_action
        + term_action_delta
        + term_velocity
        + term_tilt
        + term_unstable
        + term_slow_bonus
        + term_center_bonus
        + term_time
        + term_top_ang
    )

    if (
        (rel_xy <= still_xy)
        and (vel_mag is not None)
        and (vel_mag <= still_vel)
        and (top_ang_mag is not None)
        and (top_ang_mag <= still_top_ang)
    ):
        term_still_bonus = float(k_still)
        reward += term_still_bonus
        terms = {
            "center": term_center,
            "progress": term_progress,
            "action": term_action,
            "action_delta": term_action_delta,
            "velocity": term_velocity,
            "tilt": term_tilt,
            "slow_bonus": term_slow_bonus,
            "center_bonus": term_center_bonus,
            "unstable": term_unstable,
            "time": term_time,
            "top_ang": term_top_ang,
            "still_bonus": term_still_bonus,
            "terminal": term_terminal,
            "total": float(reward),
        }
        return reward, True, {
            "reason": "still_success",
            "rel_xy": rel_xy,
            "rel_z": rel_z,
            "top_surface_z": top_surface_z,
            "center_score": center_score,
            "action_mag": action_mag,
            "delta_mag": delta_mag,
            "tilt_deg": tilt,
            "ball_vel": ball_vel,
            "top_ang_vel": top_ang_vel,
            "reward_terms": terms,
        }

    terms = {
        "center": term_center,
        "progress": term_progress,
        "action": term_action,
        "action_delta": term_action_delta,
        "velocity": term_velocity,
        "tilt": term_tilt,
        "slow_bonus": term_slow_bonus,
        "center_bonus": term_center_bonus,
        "unstable": term_unstable,
        "time": term_time,
        "top_ang": term_top_ang,
        "still_bonus": term_still_bonus,
        "terminal": term_terminal,
        "total": float(reward),
    }
    return reward, False, {
        "reason": "ok",
        "rel_xy": rel_xy,
        "rel_z": rel_z,
        "top_surface_z": top_surface_z,
        "center_score": center_score,
        "action_mag": action_mag,
        "delta_mag": delta_mag,
        "tilt_deg": tilt,
        "ball_vel": ball_vel,
        "top_ang_vel": top_ang_vel,
        "reward_terms": terms,
    }
