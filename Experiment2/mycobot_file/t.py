import pybullet as p
import pybullet_data
import os

# 初始化
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
urdf_path = "F:/simulate/new_mycobot_pro_320_pi_2022.urdf"
if not os.path.exists(urdf_path):
    raise FileNotFoundError(f"URDF file not found at {urdf_path}")
robot = p.loadURDF(urdf_path, useFixedBase=True, flags=p.URDF_USE_SELF_COLLISION)


        # 设置初始视角
p.resetDebugVisualizerCamera(
        cameraDistance=0.8,  # 摄像机距离目标点的距离
        cameraYaw= -90,        # 摄像机的水平旋转角度（以度为单位）
        cameraPitch=-10,     # 摄像机的垂直旋转角度（以度为单位）
        cameraTargetPosition=[0, 0, 0.3]  # 摄像机目标点的位置 (x, y, z)
    )


# 加载地面
plane_id = p.loadURDF("plane.urdf")

# 创建6个滑块
slider_ids = []
for i in range(6):
    slider = p.addUserDebugParameter(
        paramName=f"Joint {i}",  # 滑块标签
        rangeMin=-3.14,         # 最小值 -π
        rangeMax=3.14,          # 最大值 π
        startValue=0            # 初始值
    )
    slider_ids.append(slider)

# 提取碰撞箱信息
num_joints = p.getNumJoints(robot)
end_effector_index = num_joints - 1  # 假设末端连杆是最后一个关节

# 添加一个调试文本的初始位置
text_id = p.addUserDebugText(
    text="末端位置: (0.0, 0.0, 0.0)",  # 初始文本
    textPosition=[0, 0, 1],           # 文本显示位置
    textColorRGB=[1, 0, 0],           # 文本颜色 (红色)
    textSize= 5                      # 文本大小
)

# 实时控制循环
while True:
    # 读取所有滑块值
    target_angles = [p.readUserDebugParameter(s) for s in slider_ids]

    # 设置关节位置（使用位置控制模式）
    for j in range(6):
        p.setJointMotorControl2(
            bodyUniqueId=robot,
            jointIndex=j,
            controlMode=p.POSITION_CONTROL,
            targetPosition=target_angles[j],
            force=500,          # 控制力矩
            maxVelocity=10      # 速度限制
        )

    # 获取末端连杆的姿态
    link_state = p.getLinkState(robot, end_effector_index)
    position = link_state[0]  # 末端连杆的位置 (x, y, z)
    orientation = link_state[1]  # 末端连杆的方向 (四元数)

    # 更新调试文本
    p.addUserDebugText(
        text=f"末端位置: {position}",
        textPosition=[0, 0, 1],  # 文本显示位置
        textColorRGB=[1, 0, 0],  # 文本颜色 (红色)
        textSize=1.5,
        replaceItemUniqueId=text_id  # 替换之前的文本
    )

    # 打印末端连杆的姿态
    print(f"末端位置: {position[0]:.2f},{position[1]:.2f},{position[2]:.2f}")
    # 进行机械臂与地面的碰撞检测
    ground_contact_points = p.getContactPoints(bodyA=robot, bodyB=plane_id)
    if ground_contact_points:
        print("机械臂与地面发生了碰撞！")

    # 进行连杆与连杆之间的碰撞检测
    link_collision = False
    for i in range(num_joints):
        for j in range(i + 1, num_joints):
            link_contact_points = p.getContactPoints(bodyA=robot, bodyB=robot, linkIndexA=i, linkIndexB=j)
            if link_contact_points:
                print(f"连杆 {i} 与连杆 {j} 发生了碰撞！")
                link_collision = True

    p.stepSimulation()
