import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from queue import Empty
L1, L2 = 1.0, 0.7  # 任意设定的连杆长度，只是用于演示，长度任意设定
import math

def calculate_rotation_matrix(roll, pitch, yaw):
    R_x = np.array([
        [1, 0, 0],
        [0, math.cos(roll), -math.sin(roll)],
        [0, math.sin(roll), math.cos(roll)]
    ])
    R_y = np.array([
        [math.cos(pitch), 0, math.sin(pitch)],
        [0, 1, 0],
        [-math.sin(pitch), 0, math.cos(pitch)]
    ])
    R_z = np.array([
        [math.cos(yaw), -math.sin(yaw), 0],
        [math.sin(yaw), math.cos(yaw), 0],
        [0, 0, 1]
    ])
    return R_z @ R_y @ R_x

# 两个IMU进行双连杆可视化函数
def imu_display_dual(queue_imu1, queue_imu2, sample_rate_hz=60.0):
    fig = plt.figure(figsize=(7,7))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_zlim(-2, 2)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.set_title("Two-link IMU visualization")

    # 两根连杆
    line1, = ax.plot([], [], [], lw=4, c='k')
    line2, = ax.plot([], [], [], lw=4, c='gray')

    # 6条坐标轴线（IMU1: r/g/b，IMU2: r/g/b），一次创建，后续只更新
    ax1_x, = ax.plot([], [], [], c='r', lw=2)
    ax1_y, = ax.plot([], [], [], c='g', lw=2)
    ax1_z, = ax.plot([], [], [], c='b', lw=2)
    ax2_x, = ax.plot([], [], [], c='r', lw=2, alpha=0.8)
    ax2_y, = ax.plot([], [], [], c='g', lw=2, alpha=0.8)
    ax2_z, = ax.plot([], [], [], c='b', lw=2, alpha=0.8)

    # 两个散点（复用）
    scatter_imu1 = ax.scatter([], [], [], s=50, c='r', label='IMU1')
    scatter_imu2 = ax.scatter([], [], [], s=50, c='b', label='IMU2')

    def get_latest(q, max_drain=500):  # 更新最新的数据，防止队列积压过多
        latest = None
        for _ in range(max_drain):
            try:
                latest = q.get_nowait()
            except Empty:
                break
        return latest

    def set_line(line, p0, p1):
        line.set_data([p0[0], p1[0]], [p0[1], p1[1]])
        line.set_3d_properties([p0[2], p1[2]])

    def set_axis_lines(R, origin, lines_triplet, scale=0.3):
        ex, ey, ez = R[:,0]*scale, R[:,1]*scale, R[:,2]*scale
        set_line(lines_triplet[0], origin, origin + ex)
        set_line(lines_triplet[1], origin, origin + ey)
        set_line(lines_triplet[2], origin, origin + ez)


    # 重要的，数据的更新和转换逻辑部分
    def update(_):
        data1 = get_latest(queue_imu1)
        data2 = get_latest(queue_imu2)
        if data1 is None or data2 is None:
            return (line1, line2, ax1_x, ax1_y, ax1_z, ax2_x, ax2_y, ax2_z, scatter_imu1, scatter_imu2)
        angleX1, angleY1, angleZ1 = map(lambda x: math.radians(float(x)), data1[9:12])
        angleX2, angleY2, angleZ2 = map(lambda x: math.radians(float(x)), data2[9:12])
        R1 = calculate_rotation_matrix(angleX1, angleY1, angleZ1)
        R2_local = calculate_rotation_matrix(angleX2, angleY2, angleZ2)
        R2 = R2_local @ R1       #把关节2的角度映射到基座坐标系
        base = np.zeros(3)       #假设基座是在原点
        end1 = R1 @ np.array([0 ,0,1.739 ])    #第一个关节末端如何表示
        end2 = end1 + R2 @ np.array([0, 0, 1.35])                          #第二个关节末端如何表示
        # 更新连杆线
        set_line(line1, base, end1)    
        set_line(line2, end1, end2)    
        # 更新IMU坐标轴线
        set_axis_lines(R1, base, (ax1_x, ax1_y, ax1_z), 0.3)
        set_axis_lines(R2, end1, (ax2_x, ax2_y, ax2_z), 0.3)
        # 更新散点
        scatter_imu1._offsets3d = ([base[0]], [base[1]], [base[2]])
        scatter_imu2._offsets3d = ([end1[0]], [end1[1]], [end1[2]])
        return (line1, line2, ax1_x, ax1_y, ax1_z, ax2_x, ax2_y, ax2_z, scatter_imu1, scatter_imu2)

    # 设定一个合理的采样率
    interval_ms = max(10, int(1000.0 / max(1.0, sample_rate_hz/2)))
    ani = FuncAnimation(fig, update, interval=interval_ms, blit=False)
    plt.show()