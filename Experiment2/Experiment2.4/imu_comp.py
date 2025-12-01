# -*- coding: utf-8 -*-
import numpy as np
import math
import time
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button

# ============== math helpers ==============
def wrap_pi(a: float) -> float:
    return (a + np.pi) % (2*np.pi) - np.pi

def calculate_rotation_matrix(phi, theta, psi):
    """Z-Y-X 欧拉角的旋转矩阵函数，这里简写为 R(phi, theta, psi)."""
    c1, s1 = np.cos(psi),   np.sin(psi)    # yaw
    c2, s2 = np.cos(theta), np.sin(theta)  # pitch
    c3, s3 = np.cos(phi),   np.sin(phi)    # roll
    Rz = np.array([[c1,-s1,0],[s1,c1,0],[0,0,1]])
    Ry = np.array([[c2,0,s2],[0,1,0],[-s2,0,c2]])
    Rx = np.array([[1,0,0],[0,c3,-s3],[0,s3,c3]])
    return Rz @ Ry @ Rx

def acc_to_tilt(ax, ay, az, g=9.80665, eps=1e-6):
    den = np.sqrt(max(ay*ay + az*az, eps))
    phi_acc   = np.arctan2(ay, az)
    theta_acc = np.arctan2(-ax, den)
    a_norm = np.sqrt(ax*ax + ay*ay + az*az)
    return phi_acc, theta_acc, a_norm

def yaw_from_mag(mx, my, mz, phi_ref, theta_ref, declination_rad=0.0, eps=1e-6):
    sp, cp = np.sin(phi_ref),   np.cos(phi_ref)
    st, ct = np.sin(theta_ref), np.cos(theta_ref)
    mx_c = mx*ct + my*sp*st + mz*cp*st
    my_c = my*cp - mz*sp
    if abs(mx_c) < eps and abs(my_c) < eps:
        psi_mag = 0.0
    else:
        psi_mag = np.arctan2(-my_c, mx_c) - declination_rad
    return wrap_pi(psi_mag)

# ============== Mahony Complementary Filter (SO3) ==============
class MahonyComplementary:
    """
    RPY-based complementary filter (Mahony AHRS, teaching version).
    update(ax,ay,az, gx,gy,gz, dt, mx=None,my=None,mz=None) -> (roll_deg, pitch_deg, yaw_deg)
    rotation_matrix() returns current RPY rotation matrix.
    """
    def __init__(self,
                 gyro_in_dps: bool = True,
                 use_mag: bool = True,
                 declination_deg: float = 0.0,
                 alpha_rp: float = 0.02,
                 alpha_yaw: float = 0.02,
                 limit_pitch_rad: float = math.radians(89.0)):
        self.gyro_in_dps = gyro_in_dps
        self.use_mag = use_mag
        self.decl = math.radians(declination_deg)
        self.alpha_rp = float(alpha_rp)
        self.alpha_yaw = float(alpha_yaw)
        self.limit_pitch = limit_pitch_rad
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.initialized = False
        self.R_ref = np.eye(3, dtype=float)

    def initialize(self, ax, ay, az, mx=None, my=None, mz=None):
        self.roll, self.pitch = acc_to_tilt(ax, ay, az)[:2]
        if self.use_mag and mx is not None:
            self.yaw = yaw_from_mag(mx, my, mz, self.roll, self.pitch, self.decl)
        else:
            self.yaw = 0.0
        self.initialized = True

    # 无需四元数相关辅助函数

    def update(self, ax, ay, az, gx, gy, gz, dt, mx=None, my=None, mz=None):
        def wrap_pi(x): #归一化函数，使角度限制在 [−π,π)区间
            return (x + math.pi) % (2*math.pi) - math.pi
        # 对角速度单位进行转换
        if self.gyro_in_dps:
            gx, gy, gz = np.deg2rad([gx, gy, gz])
        if not self.initialized:
            self.initialize(ax, ay, az, mx, my, mz)
        # 欧拉角积分
        sr, cr = math.sin(self.roll), math.cos(self.roll) # sr = sin(roll), cr = cos(roll)
        tp = math.tan(self.pitch) # tp = tan(pitch)
        cp = math.cos(self.pitch); cp = max(1e-6, cp) # cp = cos(pitch)，防止分母为零
        p, q, r = gx, gy, gz
        #计算roll, pitch, yaw角变化率
        # 使用 Z-Y-X (yaw-pitch-roll) 的欧拉角与机体系角速度的关系：
        # [phi_dot; theta_dot; psi_dot] = [[1, sinφ tanθ, cosφ tanθ],
        #                                 [0, cosφ, -sinφ],
        #                                 [0, sinφ / cosθ, cosφ / cosθ]] @ [p; q; r]
        roll_dot  = p + q * sr * tp + r * cr * tp
        pitch_dot = q * cr - r * sr
        yaw_dot   = q * sr / cp + r * cr / cp
        #下一时刻RPY角解算公式
        r_gyro = self.roll + roll_dot * dt
        p_gyro = self.pitch + pitch_dot * dt
        y_gyro = self.yaw + yaw_dot * dt
        p_gyro = max(-self.limit_pitch, min(self.limit_pitch, p_gyro))
        # 加速度计/磁力计修正
        r_acc, p_acc = acc_to_tilt(ax, ay, az)[:2]
        if self.use_mag and mx is not None:
            y_mag = yaw_from_mag(mx, my, mz, r_gyro, p_gyro, self.decl)
        else:
            y_mag = y_gyro
        a = self.alpha_rp
        ayaw = self.alpha_yaw
        self.roll  = (1.0 - a) * r_gyro + a * r_acc
        self.pitch = (1.0 - a) * p_gyro + a * p_acc
        y_err = wrap_pi(y_mag - y_gyro)
        self.yaw = wrap_pi(y_gyro + ayaw * y_err)
        return math.degrees(self.roll), math.degrees(self.pitch), math.degrees(self.yaw)

    def rotation_matrix(self):
        # 直接用calculate_rotation_matrix
        return calculate_rotation_matrix(self.roll, self.pitch, self.yaw)

    def set_reference_to_current(self):
        """Treat current pose as zero (extrinsic alignment)."""
        self.R_ref = self.rotation_matrix()

    def clear_reference(self):
        """Clear reference (identity)."""
        self.R_ref = np.eye(3, dtype=float)

    def rotation_matrix_rel(self):
        """R_rel = R_ref^T * R_current."""
        R = self.rotation_matrix()
        return self.R_ref.T @ R

    # bias相关方法已移除，简化为纯RPY逻辑

# ============== Visualization (mirrors imu_ekf2.imu_display_3d) ==============
def imu_display_3d(queue,
                   sample_rate_hz=60.0,
                   gyro_in_dps=True,
                   declination_deg=0.0,
                   use_mag=True,
                   mag_decl_deg=None,
                   mag_incl_deg=None):
    """
    Real-time display of IMU built-in Euler vs Complementary filter Euler, + 3D pose.
    Keeps the same external API/signature as imu_ekf2.imu_display_3d so main.py can stay the same.
    """
    if mag_decl_deg is not None:
        declination_deg = mag_decl_deg

    filt = MahonyComplementary(
        gyro_in_dps=gyro_in_dps,
        use_mag=use_mag,
        declination_deg=declination_deg,
        alpha_rp=0.02,
        alpha_yaw=0.02
    )

    t_data = []
    f_r, f_p, f_y = [], [], []
    imu_r, imu_p, imu_y = [], [], []

    fig = plt.figure(figsize=(12, 6))
    ax_ts = fig.add_subplot(1, 2, 1)
    ax_3d = fig.add_subplot(1, 2, 2, projection='3d')

    ax_ts.set_title("IMU Complementary ")
    ax_ts.set_xlabel("Time (s)"); ax_ts.set_ylabel("Angle (deg)")
    ax_ts.set_xlim(0, 10); ax_ts.set_ylim(-180, 180)

    l_fr, = ax_ts.plot([], [], label="Comp Roll")
    l_fp, = ax_ts.plot([], [], label="Comp Pitch")
    l_fy, = ax_ts.plot([], [], label="Comp Yaw")

    l_imu_r, = ax_ts.plot([], [], linestyle="--", label="Roll")
    l_imu_p, = ax_ts.plot([], [], linestyle="--", label="Pitch")
    l_imu_y, = ax_ts.plot([], [], linestyle="--", label="Yaw")

    ax_ts.legend(loc="upper left")

    ax_button = plt.axes([0.41, 0.02, 0.12, 0.06])
    btn = Button(ax_button, "Reset")

    ax_3d.set_title("3D Attitude (Complementary)")
    ax_3d.set_xlim([-1.2, 1.2]); ax_3d.set_ylim([-1.2, 1.2]); ax_3d.set_zlim([-1.2, 1.2])
    ax_3d.set_box_aspect([1,1,1])

    body_len = 0.8
    bx = ax_3d.plot([0, body_len], [0, 0], [0, 0])[0]
    by = ax_3d.plot([0, 0], [0, body_len], [0, 0])[0]
    bz = ax_3d.plot([0, 0], [0, 0], [0, body_len])[0]

    ibx = ax_3d.plot([0, body_len*0.7], [0, 0], [0, 0], linestyle="--")[0]
    iby = ax_3d.plot([0, 0], [0, body_len*0.7], [0, 0], linestyle="--")[0]
    ibz = ax_3d.plot([0, 0], [0, 0], [0, body_len*0.7], [0, 0], linestyle="--")[0]

    hull = np.array([[-0.4,-0.3,-0.1], [0.6,0.0,0.0], [-0.4,0.3,-0.1], [-0.4,-0.3,-0.1]])
    hull_line, = ax_3d.plot([], [], [])

    def draw_body(R, lineobj, scale=1.0):
        pts = (R @ hull.T).T * scale
        lineobj.set_data(pts[:,0], pts[:,1])
        lineobj.set_3d_properties(pts[:,2])

    start_wallclock = time.time()
    last_time_in = None
        # yaw offset for alignment
    comp_yaw_offset = 0.0
    imu_yaw_offset = 0.0

    def on_reset(_event):
        nonlocal t_data, f_r, f_p, f_y, imu_r, imu_p, imu_y, comp_yaw_offset, imu_yaw_offset
        t_data.clear(); f_r.clear(); f_p.clear(); f_y.clear()
        imu_r.clear(); imu_p.clear(); imu_y.clear()
        filt.__init__(gyro_in_dps=gyro_in_dps, use_mag=use_mag, declination_deg=declination_deg)
        # 记录当前yaw作为offset
        # 需要先处理一帧数据，若无数据则offset为0
        if not queue.empty():
            row = queue.get()
            if row is not None and len(row) >= 12:
                ax_, ay_, az_ = float(row[0]), float(row[1]), float(row[2])
                gx_, gy_, gz_ = float(row[3]), float(row[4]), float(row[5])
                mx_, my_, mz_ = (float(row[6]), float(row[7]), float(row[8])) if len(row) >= 9 else (None, None, None)
                imu_roll_deg, imu_pitch_deg, imu_yaw_deg = (float(row[9]), float(row[10]), float(row[11])) if len(row) >= 12 else (np.nan, np.nan, np.nan)
                dt = 1.0/float(sample_rate_hz)
                cr, cp, cy = filt.update(ax_, ay_, az_, gx_, gy_, gz_, dt, mx_, my_, mz_)
                comp_yaw_offset = cy
                imu_yaw_offset = imu_yaw_deg
            else:
                comp_yaw_offset = 0.0
                imu_yaw_offset = 0.0
        else:
            comp_yaw_offset = 0.0
            imu_yaw_offset = 0.0

    btn.on_clicked(on_reset)

    def update(_frame):
        nonlocal last_time_in
        processed = 0
        while not queue.empty():
            row = queue.get()
            if row is None or len(row) < 12:
                continue
            ax_, ay_, az_ = float(row[0]), float(row[1]), float(row[2])
            gx_, gy_, gz_ = float(row[3]), float(row[4]), float(row[5])
            mx_, my_, mz_ = (float(row[6]), float(row[7]), float(row[8])) if len(row) >= 9 else (None, None, None)

            imu_roll_deg, imu_pitch_deg, imu_yaw_deg = (float(row[9]), float(row[10]), float(row[11])) if len(row) >= 12 else (np.nan, np.nan, np.nan)

            if len(row) >= 18:
                t_in = float(row[16])
                dt = 1.0/float(sample_rate_hz) if last_time_in is None else max(1e-3, t_in - last_time_in)
                last_time_in = t_in
            else:
                dt = 1.0/float(sample_rate_hz)

            cr, cp, cy = filt.update(ax_, ay_, az_, gx_, gy_, gz_, dt, mx_, my_, mz_)

            t_now = time.time() - start_wallclock
            # yaw对齐
            f_r.append(cr)
            f_p.append(cp)
            f_y.append(cy - comp_yaw_offset)
            imu_r.append(imu_roll_deg)
            imu_p.append(imu_pitch_deg)
            imu_y.append(imu_yaw_deg - imu_yaw_offset)
            t_data.append(t_now)

            while t_data and (t_now - t_data[0] > 10.0):
                t_data.pop(0); f_r.pop(0); f_p.pop(0); f_y.pop(0); imu_r.pop(0); imu_p.pop(0); imu_y.pop(0)

            processed += 1

        if processed:
            l_fr.set_data(t_data, f_r); l_fp.set_data(t_data, f_p); l_fy.set_data(t_data, f_y)
            l_imu_r.set_data(t_data, imu_r); l_imu_p.set_data(t_data, imu_p); l_imu_y.set_data(t_data, imu_y)
            ax_ts.set_xlim(max(0, t_data[-1]-10), t_data[-1])

            Rb = filt.rotation_matrix().T  # 取转置修正方向
            bx.set_data([0, Rb[0,0]], [0, Rb[1,0]]); bx.set_3d_properties([0, Rb[2,0]])
            by.set_data([0, Rb[0,1]], [0, Rb[1,1]]); by.set_3d_properties([0, Rb[2,1]])
            bz.set_data([0, Rb[0,2]], [0, Rb[1,2]]); bz.set_3d_properties([0, Rb[2,2]])
            draw_body(Rb, hull_line, scale=1.0)

            if not np.isnan(imu_r[-1]) and not np.isnan(imu_p[-1]) and not np.isnan(imu_y[-1]):
                pr, pp, py = np.deg2rad([imu_r[-1], imu_p[-1], imu_y[-1] + imu_yaw_offset])
                Ri = calculate_rotation_matrix(pr, pp, py)
                ibx.set_data([0, Ri[0,0]*0.8], [0, Ri[1,0]*0.8]); ibx.set_3d_properties([0, Ri[2,0]*0.8])
                iby.set_data([0, Ri[0,1]*0.8], [0, Ri[1,1]*0.8]); iby.set_3d_properties([0, Ri[2,1]*0.8])
                ibz.set_data([0, Ri[0,2]*0.8], [0, Ri[1,2]*0.8]); ibz.set_3d_properties([0, Ri[2,2]*0.8])

        return (l_fr, l_fp, l_fy, l_imu_r, l_imu_p, l_imu_y, bx, by, bz, ibx, iby, ibz, hull_line)

    ani = FuncAnimation(fig, update, interval=50, blit=False)
    plt.tight_layout()
    plt.show()
