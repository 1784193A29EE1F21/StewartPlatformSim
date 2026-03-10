# env_motrix.py
import motrixsim as mtx
import numpy as np
import math
from scipy.spatial.transform import Rotation
from reward import compute_reward_and_done


class StewartEnv:
    def __init__(self, xml_path="model.xml"):
        # === 完全照搬你 main.py ===
        self.model = mtx.load_model(xml_path)
        self.data = mtx.SceneData(self.model)
        mtx.forward_kinematic(self.model, self.data)

        self.top = self.model.get_body("top")
        self.ball = self.model.get_body("ball")

        self.top_pos_init = self.top.get_pose(self.data)[0:3]

        self.bottom_connect_pos = []
        self.leg_length_init = []
        self.top_connect_offset = []

        for i in range(3):
            for j in range(2):
                top_connect = self.model.get_link(f"top_connect{j}{i}")
                leg = self.model.get_link(f"leg{j}{i}")
                self.bottom_connect_pos.append(leg.get_pose(self.data)[0:3])
                top_connect_pos = top_connect.get_pose(self.data)[0:3]
                self.leg_length_init.append(
                    np.linalg.norm(top_connect_pos - self.bottom_connect_pos[-1])
                )
                self.top_connect_offset.append(top_connect_pos - self.top_pos_init)

        self.actuators = [self.model.get_actuator(f"a{i}") for i in range(6)]
        self.phy_steps = math.ceil(0.02 / self.model.options.timestep)

        # RL 控制目标
        self.target_pos = self.top_pos_init.copy()
        self.target_rot = Rotation.from_euler("xyz", [0, 0, 0], degrees=True)

        self.target_pos_min = self.target_pos - np.array([0.5, 0.5, 0.5])
        self.target_pos_max = self.target_pos + np.array([0.5, 0.5, 0.5])

        self.prev_ball_pos = self.ball.get_pose(self.data)[0:3].copy()
        self.last_ball_vel = np.zeros(3, dtype=float)
        top_pose_init = self.top.get_pose(self.data)
        quat_xyzw_init = np.array(top_pose_init[3:7], dtype=float)
        if not np.isfinite(quat_xyzw_init).all() or np.linalg.norm(quat_xyzw_init) < 1e-6:
            quat_xyzw_init = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        self.prev_top_rot = Rotation.from_quat(quat_xyzw_init)
        self.filtered_top_ang_vel = np.zeros(3, dtype=float)
        self.last_top_ang_vel = np.zeros(3, dtype=float)
        self.dt = float(self.model.options.timestep) * self.phy_steps

        # task-specific parameters
        self.platform_radius = 0.8
        self.top_surface_offset = 0.1
        self.ball_radius = 0.10
        self.init_tilt_deg = 12.0
        self.min_init_tilt_deg = 5.0
        self.init_ball_radius_ratio = 0.5
        self.prev_rel_xy = None
        self.still_xy = 0.12
        self.still_center_xy = 0.03
        self.still_vel = 0.07
        self.still_xy_hysteresis = 1.15
        self.still_vel_hysteresis = 1.20
        self.still_window_active = False
        self.zero_vel_thresh = 0.05
        self.prev_zero_vel_rel_xy = None
        self.still_top_ang_vel = 0.25
        self.slow_vel = 0.12
        self.k_still = 12.0
        self.k_still_center = 0.0
        self.still_steps_needed = 6
        self.fall_penalty = -10.0
        self.max_episode_steps = 600
        self.timeout_penalty = -0.6
        self.episode_steps = 0
        self.still_steps = 0
        self.vel_smooth = 0.35
        self.filtered_ball_vel = np.zeros(3, dtype=float)
        self.k_center = 1.8
        self.k_progress = 0.9
        self.k_action = 0.0
        self.k_action_delta = 0.03
        self.k_vel = 0.45
        self.k_tilt = 0.015
        self.k_time = 0.005
        self.k_slow = 1.2
        self.k_center_bonus = 0.2
        self.k_unstable = 0.45
        self.k_top_ang = 0.12
        self.progress_clip = 0.05
        self.action_smooth = 0.45
        self.center_control_radius = 0.10
        self.center_control_min_gain = 0.35
        self.prev_action_exec = np.zeros(6, dtype=float)

    # === 你原 main.py 的逆解，原封不动 ===
    def compute_leg_joint_pos(self, i, target_pos, target_rot):
        expected_connect_pos = target_pos + target_rot.apply(self.top_connect_offset[i])
        return (
            np.linalg.norm(expected_connect_pos - self.bottom_connect_pos[i])
            - self.leg_length_init[i]
        )

    def reset(self, spawn_ball=True, settle_time=1.0, rebuild_scene=False):
        # Reuse SceneData by default to avoid per-episode native allocations.
        # This is critical when running many parallel envs (e.g. 100 envs).
        if rebuild_scene:
            self.data = mtx.SceneData(self.model)
        mtx.forward_kinematic(self.model, self.data)

        self.target_pos = self.top_pos_init.copy()
        roll = np.random.choice([-1.0, 1.0]) * np.random.uniform(self.min_init_tilt_deg, self.init_tilt_deg)
        pitch = np.random.choice([-1.0, 1.0]) * np.random.uniform(self.min_init_tilt_deg, self.init_tilt_deg)
        self.target_rot = Rotation.from_euler("xyz", [roll, pitch, 0.0], degrees=True)

        if self.top.floatingbase is not None:
            self.top.floatingbase.set_translation(self.data, self.target_pos)
            self.top.floatingbase.set_rotation(self.data, self.target_rot.as_quat())
            self.top.floatingbase.set_global_linear_velocity(self.data, [0.0, 0.0, 0.0])
            self.top.floatingbase.set_global_angular_velocity(self.data, [0.0, 0.0, 0.0])

        # hide ball initially
        if self.ball.floatingbase is not None:
            self.ball.floatingbase.set_translation(self.data, [0.0, 0.0, -10.0])
            self.ball.floatingbase.set_rotation(self.data, [0.0, 0.0, 0.0, 1.0])
            self.ball.floatingbase.set_global_linear_velocity(self.data, [0.0, 0.0, 0.0])
            self.ball.floatingbase.set_global_angular_velocity(self.data, [0.0, 0.0, 0.0])

        # allow platform to settle before spawning the ball
        if settle_time > 0.0:
            settle_steps = max(1, int(round(settle_time / self.dt)))
            for _ in range(settle_steps):
                for i in range(6):
                    q = self.compute_leg_joint_pos(i, self.target_pos, self.target_rot)
                    self.actuators[i].set_ctrl(self.data, q)
                mtx.step(self.model, self.data)

        if spawn_ball:
            self.spawn_ball()
        else:
            mtx.forward_kinematic(self.model, self.data)

        for i in range(6):
            self.actuators[i].set_ctrl(self.data, 0.0)

        self.prev_ball_pos = self.ball.get_pose(self.data)[0:3].copy()
        self.last_ball_vel = np.zeros(3, dtype=float)
        self.last_top_ang_vel = np.zeros(3, dtype=float)
        self.filtered_ball_vel = np.zeros(3, dtype=float)
        self.filtered_top_ang_vel = np.zeros(3, dtype=float)
        top_pose = self.top.get_pose(self.data)
        quat_xyzw = np.array(top_pose[3:7], dtype=float)
        if not np.isfinite(quat_xyzw).all() or np.linalg.norm(quat_xyzw) < 1e-6:
            quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        self.prev_top_rot = Rotation.from_quat(quat_xyzw)
        self.prev_rel_xy = self._compute_rel_xy()
        self.prev_zero_vel_rel_xy = None
        self.episode_steps = 0
        self.still_steps = 0
        self.still_window_active = False
        self.prev_action_exec = np.zeros(6, dtype=float)

        return self._get_obs()

    def spawn_ball(self):
        # randomize ball position on the platform (local frame)
        r = self.platform_radius * self.init_ball_radius_ratio * np.sqrt(np.random.uniform(0.0, 1.0))
        theta = np.random.uniform(0.0, 2.0 * np.pi)
        local_xy = np.array([r * np.cos(theta), r * np.sin(theta), 0.0], dtype=float)
        local_z = self.top_surface_offset + self.ball_radius
        local_pos = np.array([local_xy[0], local_xy[1], local_z], dtype=float)
        world_pos = self.target_pos + self.target_rot.apply(local_pos)

        if self.ball.floatingbase is not None:
            self.ball.floatingbase.set_translation(self.data, world_pos)
            self.ball.floatingbase.set_rotation(self.data, [0.0, 0.0, 0.0, 1.0])
            self.ball.floatingbase.set_global_linear_velocity(self.data, [0.0, 0.0, 0.0])
            self.ball.floatingbase.set_global_angular_velocity(self.data, [0.0, 0.0, 0.0])

        mtx.forward_kinematic(self.model, self.data)
        self.prev_ball_pos = self.ball.get_pose(self.data)[0:3].copy()
        self.last_ball_vel = np.zeros(3, dtype=float)
        self.last_top_ang_vel = np.zeros(3, dtype=float)
        self.filtered_top_ang_vel = np.zeros(3, dtype=float)
        top_pose = self.top.get_pose(self.data)
        quat_xyzw = np.array(top_pose[3:7], dtype=float)
        if not np.isfinite(quat_xyzw).all() or np.linalg.norm(quat_xyzw) < 1e-6:
            quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        self.prev_top_rot = Rotation.from_quat(quat_xyzw)

    def step(self, action):
        raw_action = np.clip(action, -1.0, 1.0)
        action = (
            self.action_smooth * raw_action
            + (1.0 - self.action_smooth) * self.prev_action_exec
        )
        action_delta = action - self.prev_action_exec
        self.prev_action_exec = action

        # action = Δx Δy Δz Δroll Δpitch Δyaw
        self._apply_pose_delta(action)

        for i in range(6):
            q = self.compute_leg_joint_pos(i, self.target_pos, self.target_rot)
            self.actuators[i].set_ctrl(self.data, q)

        for _ in range(self.phy_steps):
            mtx.step(self.model, self.data)
        self.episode_steps += 1

        obs = self._get_obs()
        reward, done, info = compute_reward_and_done(
            self.model,
            self.data,
            action,
            platform_radius=self.platform_radius,
            top_surface_offset=self.top_surface_offset,
            ball_radius=self.ball_radius,
            k_center=self.k_center,
            k_progress=self.k_progress,
            k_action=self.k_action,
            k_action_delta=self.k_action_delta,
            k_vel=self.k_vel,
            k_tilt=self.k_tilt,
            k_time=self.k_time,
            k_still=self.k_still,
            k_still_center=self.k_still_center,
            k_slow=self.k_slow,
            k_center_bonus=self.k_center_bonus,
            k_unstable=self.k_unstable,
            k_top_ang=self.k_top_ang,
            progress_clip=self.progress_clip,
            still_xy=self.still_xy,
            still_center_xy=self.still_center_xy,
            still_vel=self.still_vel,
            zero_vel_thresh=self.zero_vel_thresh,
            still_top_ang=self.still_top_ang_vel,
            slow_vel=self.slow_vel,
            fall_penalty=self.fall_penalty,
            prev_rel_xy=self.prev_rel_xy,
            prev_zero_vel_rel_xy=self.prev_zero_vel_rel_xy,
            ball_vel=self.last_ball_vel,
            top_ang_vel=self.last_top_ang_vel,
            action_delta=action_delta,
        )
        # update for next step's progress reward
        if isinstance(info, dict) and "rel_xy" in info:
            self.prev_rel_xy = float(info["rel_xy"])
        else:
            self.prev_rel_xy = self._compute_rel_xy()

        if isinstance(info, dict):
            rel_xy = info.get("rel_xy")
            ball_vel = info.get("ball_vel")
            top_ang_vel = info.get("top_ang_vel")
        else:
            rel_xy = None
            ball_vel = None
            top_ang_vel = None

        vel_mag = None
        vel_xy = None
        if isinstance(info, dict):
            vel_xy_raw = info.get("vel_xy")
            if vel_xy_raw is not None:
                try:
                    vel_xy = float(vel_xy_raw)
                except (TypeError, ValueError):
                    vel_xy = None
        if vel_xy is None and ball_vel is not None:
            ball_vel = np.asarray(ball_vel, dtype=float)
            vel_xy = float(np.linalg.norm(ball_vel[:2]))

        if rel_xy is not None and vel_xy is not None and vel_xy <= self.zero_vel_thresh:
            self.prev_zero_vel_rel_xy = float(rel_xy)

        # Hysteresis for stillness detection:
        # enter by strict threshold, keep streak with slightly looser threshold
        # to avoid repeated break/re-enter around the boundary.
        if rel_xy is not None and vel_xy is not None:
            still_xy_enter = float(self.still_xy)
            still_vel_enter = float(self.still_vel)
            still_xy_exit = float(self.still_xy * self.still_xy_hysteresis)
            still_vel_exit = float(self.still_vel * self.still_vel_hysteresis)
            if self.still_window_active:
                if rel_xy <= still_xy_exit and vel_xy <= still_vel_exit:
                    self.still_steps += 1
                else:
                    self.still_window_active = False
                    self.still_steps = 0
            else:
                if rel_xy <= still_xy_enter and vel_xy <= still_vel_enter:
                    self.still_window_active = True
                    self.still_steps = 1
                else:
                    self.still_steps = 0
        else:
            self.still_window_active = False
            self.still_steps = 0

        # Require a stillness streak to finish; avoid one-step termination and
        # avoid repeating terminal still bonus every step while building streak.
        if done and isinstance(info, dict) and info.get("reason") == "still_success" and self.still_steps_needed > 1:
            terms = info.get("reward_terms")
            if isinstance(terms, dict):
                still_bonus = float(terms.get("still_bonus", 0.0))
                still_center_bonus = float(terms.get("still_center_bonus", 0.0))
                reward -= (still_bonus + still_center_bonus)
                terms["still_bonus"] = 0.0
                terms["still_center_bonus"] = 0.0
                terms["total"] = float(reward)
                info["reward_terms"] = terms
            info["reason"] = "still_hold"
            done = False

        if (not done) and self.still_steps_needed > 1 and self.still_steps >= self.still_steps_needed:
            done = True
            streak_still_bonus = float(self.k_still)
            streak_center_bonus = (
                float(self.k_still_center)
                if (rel_xy is not None and rel_xy <= self.still_center_xy)
                else 0.0
            )
            reward += streak_still_bonus + streak_center_bonus
            if isinstance(info, dict):
                terms = info.get("reward_terms")
                if isinstance(terms, dict):
                    terms["still_bonus"] = float(terms.get("still_bonus", 0.0)) + streak_still_bonus
                    terms["still_center_bonus"] = float(terms.get("still_center_bonus", 0.0)) + streak_center_bonus
                    terms["total"] = float(reward)
                info = {
                    **info,
                    "reason": "still_streak",
                    "still_steps": self.still_steps,
                    "center_streak_bonus": streak_center_bonus,
                    "reward_terms": terms if isinstance(terms, dict) else info.get("reward_terms"),
                }

        if (
            (not done)
            and self.max_episode_steps > 0
            and self.episode_steps >= self.max_episode_steps
        ):
            done = True
            reward += float(self.timeout_penalty)
            if isinstance(info, dict):
                terms = info.get("reward_terms")
                if isinstance(terms, dict):
                    terms["terminal"] = float(terms.get("terminal", 0.0)) + float(self.timeout_penalty)
                    terms["total"] = float(reward)
                info = {
                    **info,
                    "reason": "timeout",
                    "episode_steps": int(self.episode_steps),
                    "reward_terms": terms if isinstance(terms, dict) else info.get("reward_terms"),
                }

        if done and isinstance(info, dict) and info.get("reason") not in {"still_success", "still_streak"}:
            self.still_steps = 0
            self.still_window_active = False
        return obs, reward, done, info

    def _apply_pose_delta(self, action):
        pos_scale = 0.02
        rot_scale = 1.0  # degrees
        gain = 1.0
        if self.center_control_radius > 0.0 and self.center_control_min_gain < 1.0:
            rel_xy_now = self._compute_rel_xy()
            if np.isfinite(rel_xy_now):
                ratio = float(np.clip(rel_xy_now / max(self.center_control_radius, 1e-6), 0.0, 1.0))
                gain = float(
                    self.center_control_min_gain
                    + (1.0 - self.center_control_min_gain) * ratio
                )
        act_eff = action * gain

        self.target_pos += act_eff[:3] * pos_scale
        self.target_pos = np.clip(self.target_pos,
                                  self.target_pos_min,
                                  self.target_pos_max)

        drot = Rotation.from_euler("xyz", act_eff[3:] * rot_scale, degrees=True)
        try:
            new_rot = drot * self.target_rot
        except ValueError:
            # fallback if rotation state becomes invalid
            new_rot = drot * Rotation.from_euler("xyz", [0.0, 0.0, 0.0], degrees=True)
        roll, pitch, yaw = new_rot.as_euler("xyz", degrees=True)
        roll = np.clip(roll, -15.0, 15.0)
        pitch = np.clip(pitch, -15.0, 15.0)
        self.target_rot = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True)

    def _get_obs(self):
        top_pose = self.top.get_pose(self.data)
        ball_pose = self.ball.get_pose(self.data)
        top_pos = np.array(top_pose[0:3], dtype=float)
        ball_pos = np.array(ball_pose[0:3], dtype=float)

        # Finite-difference velocity (MotrixSim lacks get_velocity)
        ball_vel = (ball_pos - self.prev_ball_pos) / self.dt
        self.prev_ball_pos = ball_pos
        # Smooth velocity to reduce jitter in stillness detection.
        self.filtered_ball_vel = (
            self.vel_smooth * ball_vel
            + (1.0 - self.vel_smooth) * self.filtered_ball_vel
        )
        self.last_ball_vel = self.filtered_ball_vel

        quat_xyzw = np.array(top_pose[3:7], dtype=float)
        if not np.isfinite(quat_xyzw).all() or np.linalg.norm(quat_xyzw) < 1e-6:
            quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        rot_world_to_top = Rotation.from_quat(quat_xyzw)
        drot = rot_world_to_top * self.prev_top_rot.inv()
        top_ang_vel = drot.as_rotvec() / max(self.dt, 1e-8)
        if not np.isfinite(top_ang_vel).all():
            top_ang_vel = np.zeros(3, dtype=float)
        self.filtered_top_ang_vel = (
            self.vel_smooth * top_ang_vel
            + (1.0 - self.vel_smooth) * self.filtered_top_ang_vel
        )
        self.last_top_ang_vel = self.filtered_top_ang_vel
        self.prev_top_rot = rot_world_to_top
        rel = rot_world_to_top.inv().apply(ball_pos - top_pos)
        roll, pitch, _ = rot_world_to_top.as_euler("xyz", degrees=True)
        roll_norm = roll / 15.0
        pitch_norm = pitch / 15.0

        # obs: ball_pos(3) + filtered_ball_vel(3) + top_pos(3) + ball_rel_top(3) + roll/pitch(2)
        obs = np.concatenate([ball_pos, self.filtered_ball_vel, top_pos, rel, [roll_norm, pitch_norm]])
        return obs.astype(np.float32)

    def _compute_rel_xy(self):
        top_pose = self.top.get_pose(self.data)
        ball_pose = self.ball.get_pose(self.data)
        top_pos = np.array(top_pose[0:3], dtype=float)
        ball_pos = np.array(ball_pose[0:3], dtype=float)
        quat_xyzw = np.array(top_pose[3:7], dtype=float)
        if not np.isfinite(quat_xyzw).all() or np.linalg.norm(quat_xyzw) < 1e-6:
            quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        rot_world_to_top = Rotation.from_quat(quat_xyzw)
        rel = rot_world_to_top.inv().apply(ball_pos - top_pos)
        return float(np.linalg.norm(rel[0:2]))
