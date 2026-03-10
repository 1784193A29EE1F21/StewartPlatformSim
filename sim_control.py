# sim_control.py
import numpy as np
from scipy.spatial.transform import Rotation

class StewartController:
    def __init__(self, model):
        self.model = model
        self.actuators = [model.get_actuator(f"a{i}") for i in range(6)]
        self.top = model.get_link("top")

        # 你原 main.py 里的这俩概念
        self.target_pos = np.zeros(3)
        self.target_rot = np.eye(3)

    def set_target_delta(self, action,
                         pos_scale=0.02,          # 每步最大平移（m），演示+稳定
                         rot_scale_deg=0.5,       # 每步最大转角（deg）
                         max_tilt_deg=20.0):      # 控制端再限一次，防卡死
        action = np.asarray(action, dtype=float)

        dpos = action[0:3] * pos_scale
        drot_deg = action[3:6] * rot_scale_deg

        # 更新目标位置
        self.target_pos = self.target_pos + dpos

        # 更新目标姿态（增量旋转）
        drot = Rotation.from_euler("xyz", drot_deg, degrees=True).as_matrix()
        self.target_rot = self.target_rot @ drot

        # 倾角限幅：只限制 roll/pitch（可保留 yaw）
        rpy = Rotation.from_matrix(self.target_rot).as_euler("xyz", degrees=True)
        rpy[0] = np.clip(rpy[0], -max_tilt_deg, max_tilt_deg)  # roll
        rpy[1] = np.clip(rpy[1], -max_tilt_deg, max_tilt_deg)  # pitch
        self.target_rot = Rotation.from_euler("xyz", rpy, degrees=True).as_matrix()

    def compute_leg_joint_pos(self, target_pos, target_rot):
        """
        TODO: 把你 main.py 里已有的 compute_leg_joint_pos() 搬过来即可
        返回 6 个滑杆位置 q（对应 slide00/01/02/10/11/12）
        """
        raise NotImplementedError

    def apply(self, data):
        q = self.compute_leg_joint_pos(self.target_pos, self.target_rot)

        # 写入 actuator ctrl
        for i in range(6):
            self.actuators[i].set_ctrl(data, float(q[i]))
