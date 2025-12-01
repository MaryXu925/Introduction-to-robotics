import numpy as np
import pybullet as p
import pybullet_data

def DH_table(alpha, a, theta, d):
    """根据改进DH参数计算变换矩阵（Modified DH）

    说明：本函数当前未在仿真路径中使用，保留做数学验证/备用。
    T = RotZ(theta) @ TransZ(d) @ TransX(a) @ RotX(alpha)
    """
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st, 0.0, a],
        [st * ca, ct * ca, -sa, -sa * d],
        [st * sa, ct * sa, ca, ca * d],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)

class MyCobotSimulator:
    def __init__(self, urdf_path, num_joints = 6):
        self.urdf_path = urdf_path
        self.num_joints = num_joints
        self.client = None
        self.robot_id = None
        self.plane_id = None
        self._pos = np.zeros(3, dtype=float)
        self._rpy = np.zeros(3, dtype=float)

    def __enter__(self):
        self.client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.robot_id = p.loadURDF(
            self.urdf_path,
            useFixedBase = True,
            flags = p.URDF_USE_SELF_COLLISION
        )
        self.plane_id = p.loadURDF("plane.urdf")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        p.disconnect(self.client)

    def forward_kinematics(self, joint_angles): 
        """正向运动学：根据关节角设置关节状态，返回末端齐次变换矩阵。

        同时缓存末端位置(self._pos)与欧拉角rpy(self._rpy)，供 get_pos/get_rpy 使用。
        """
        # 将前 num_joints 个关节设置为给定角度
        total_joints = p.getNumJoints(self.robot_id)
        n = min(self.num_joints, total_joints)
        for i in range(n):
            p.resetJointState(self.robot_id, i, float(joint_angles[i]))

        # 推进一步，确保状态更新
        p.stepSimulation()

        # 取最后一个 link 作为末端（通常为法兰/工具固定块），即最后一个关节的子链接
        ee_link_index = total_joints - 1 if total_joints > 0 else -1
        if ee_link_index < 0:
            # 没有关节，退化为基座
            pos = np.zeros(3, dtype=float)
            quat = (0.0, 0.0, 0.0, 1.0)
        else:
            link_state = p.getLinkState(self.robot_id, ee_link_index, computeForwardKinematics=True)
            pos = np.array(link_state[4], dtype=float)  # worldLinkFramePosition
            quat = link_state[5]                        # worldLinkFrameOrientation (x,y,z,w)

        # 更新缓存的位姿
        self._pos = pos
        rpy = p.getEulerFromQuaternion(quat)
        self._rpy = np.array(rpy, dtype=float)

        # 由四元数得到旋转矩阵
        rot_flat = p.getMatrixFromQuaternion(quat)  # 长度9，按行主序
        R = np.array(rot_flat, dtype=float).reshape(3, 3)
        T = np.eye(4, dtype=float)
        T[:3, :3] = R
        T[:3, 3] = pos
        return T
    
    def get_pos(self):
        """返回在最近一次 forward_kinematics 计算后缓存的末端位置 (x,y,z)。"""
        return self._pos
    
    def get_rpy(self):
        """返回在最近一次 forward_kinematics 计算后缓存的末端欧拉角 (roll, pitch, yaw)。"""
        return self._rpy

    def check_collision(self, joint_angles):
        """检查自碰撞和地面碰撞"""
        for i in range(self.num_joints):
            p.resetJointState(self.robot_id, i, joint_angles[i])

        # 执行仿真以更新碰撞检测
        p.stepSimulation()

        # 自碰撞
        for i in range(self.num_joints):
            for j in range(i + 2, self.num_joints):
                if p.getContactPoints(self.robot_id, self.robot_id, i, j):
                    return True

        # 地面碰撞
        if p.getContactPoints(self.robot_id, self.plane_id):
            return True

        return False