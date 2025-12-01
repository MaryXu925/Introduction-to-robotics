import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import math
import numpy as np

def main(queue_imu1):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title("Real-Time IMU Orientation (Single IMU)")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_xlim([-0.2, 0.2])
    ax.set_ylim([-0.2, 0.2])
    ax.set_zlim([-0.2, 0.2])

    # IMU坐标轴
    imu_x, = ax.plot([0, 0], [0, 0], [0, 0], color="r", label="IMU X")
    imu_y, = ax.plot([0, 0], [0, 0], [0, 0], color="g", label="IMU Y")
    imu_z, = ax.plot([0, 0], [0, 0], [0, 0], color="b", label="IMU Z")
    ax.legend()

    def calculate_rotation_matrix(angleX, angleY, angleZ):
        """从 Z-Y-X欧拉角 生成旋转矩阵"""
        #根据得到的欧拉角，填写绕xyz轴的旋转矩阵
        cx, cy, cz = np.cos(angleX), np.cos(angleY), np.cos(angleZ)
        sx, sy, sz = np.sin(angleX), np.sin(angleY), np.sin(angleZ)
        # 绕 X 轴旋转
        R_x = np.array([
            [1, 0, 0],
            [0, cx, -sx],
            [0, sx, cx]
        ])

        # 绕 Y 轴旋转
        R_y = np.array([
            [cy, 0, sy],
            [0, 1, 0],
            [-sy, 0, cy]
        ])

        # 绕 Z 轴旋转
        R_z = np.array([
            [cz, -sz, 0],
            [sz, cz, 0],
            [0, 0, 1]
        ])
        return R_z @ R_y @ R_x

    def update(frame):
        # 只取最新一帧数据
        while not queue_imu1.empty():
            data_imu1 = queue_imu1.get()
        if 'data_imu1' in locals():
            # 假定 angleX/angleY/angleZ 在 data_imu1[9:12]，单位为度
            angleX, angleY, angleZ = map(math.radians, (data_imu1[9], data_imu1[10], data_imu1[11]))
            R = calculate_rotation_matrix(angleX, angleY, angleZ)
            print("IMU Angles (deg): X={:.2f}, Y={:.2f}, Z={:.2f}".format)
            origin = np.array([0, 0, 0])
            scale = 0.15
            # X轴
            imu_x.set_data([origin[0], origin[0] + R[0, 0] * scale],
                           [origin[1], origin[1] + R[1, 0] * scale])
            imu_x.set_3d_properties([origin[2], origin[2] + R[2, 0] * scale])
            # Y轴
            imu_y.set_data([origin[0], origin[0] + R[0, 1] * scale],
                           [origin[1], origin[1] + R[1, 1] * scale])
            imu_y.set_3d_properties([origin[2], origin[2] + R[2, 1] * scale])
            # Z轴
            imu_z.set_data([origin[0], origin[0] + R[0, 2] * scale],
                           [origin[1], origin[1] + R[1, 2] * scale])
            imu_z.set_3d_properties([origin[2], origin[2] + R[2, 2] * scale])
        return imu_x, imu_y, imu_z

    ani = FuncAnimation(fig, update, interval=50)
    plt.show()