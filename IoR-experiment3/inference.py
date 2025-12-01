import torch
from modules.modules import *
import ikpy.chain
import numpy as np
import json
import argparse
from scipy.spatial.transform import Rotation as R
from utils.simulator import MyCobotSimulator
from scipy.interpolate import CubicHermiteSpline

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_config(path):
    with open(path, 'r') as f:
        config_dict = json.load(f)
    
    # 创建新的argparse命名空间并加载配置
    parser = argparse.ArgumentParser()
    for key, value in config_dict.items():
        parser.add_argument(f'--{key}', type=type(value), default=value)
    
    return parser.parse_args([])  # 传入空列表避免解析命令行参数

def inference(cfg, upper, lower, hypernet, mainnet, sim, init_joint_angles = None, input_positions = None, delta = torch.tensor([[0, 0, 0, 0, 0, 0]], dtype=torch.float).to(device)):
    """
    进行推理计算，找到最小关节移动量对应的解
    :param cfg: 配置参数
    :param upper, lower: 关节角度的上下界
    :param hypernet: 超网络模型
    :param mainnet: 主网络模型
    :param input_positions: 输入位置数组
    :param init_joint_angles: 初始关节角度数组
    :return: 最小关节移动量对应的解
    """
    if input_positions is None:
        # 使用默认测试位置
        input_positions = np.array([[0.2, 0.1, 0.3, 3, 0.1, 0.2]])
        print("[WARNING] 使用默认测试位置")

    # 将输入位置转换为torch张量并移动到GPU
    positions = torch.from_numpy(input_positions).float().to(device)
    # 初始化关节角度张量
    joint_angles = torch.tensor([[0, 0, 0, 0, 0, 0]], dtype=torch.float).to(device)

    predicted_weights = hypernet(positions)

    min_rpy_error = float('inf')
    best_solution = None

    sampled_solutions = []
    # 处理初始关节角：允许为 None/列表/tensor，并与设备匹配
    if init_joint_angles is None:
        init_joint_angles = joint_angles  # 使用零姿态作为初值
    else:
        if not torch.is_tensor(init_joint_angles):
            init_joint_angles = torch.tensor(init_joint_angles, dtype=torch.float32)
        init_joint_angles = init_joint_angles.to(device)
        # 可选的小偏置引导搜索
        if delta is not None:
            init_joint_angles = init_joint_angles + 0.5 * delta
    for _ in range(cfg.num_solutions_validation * 10):
        # validate 接口: validate(x, weights, lower, upper, init_joint_angles=None)
        sample, _ = mainnet.validate(torch.ones(joint_angles.shape[0], 1).to(device),
                                     predicted_weights, lower, upper, init_joint_angles)
        sampled_solutions.append(sample)

    for sample in sampled_solutions:
        for k in range(len(positions)):
            joint_angle = [sample[i][k].item() for i in range(cfg.num_joints)]
            print(f"关节角度: {np.round(np.rad2deg(joint_angle), 2)}")

            try:
                if sim.check_collision(joint_angle):
                    print("检测到碰撞，跳过该解")
                    continue

                # 获取目标数据 (目标末端位姿: 位置 + RPY)
                target_data = positions[k].detach().cpu().numpy()  # shape (6,)
                target_pos = target_data[:3]
                target_rpy = target_data[3:]

                # TODO
                # 计算正运动学得到末端位置
                # 计算姿态
                # 计算位置误差
                # 计算姿态误差
                sim.forward_kinematics(joint_angle)  # 内部更新 sim.get_pos(), sim.get_rpy()
                pos_pred = np.array(sim.get_pos())
                rpy_pred = np.array(sim.get_rpy())

                # 位置 RMSE (单样本 -> sqrt(均方差))
                pos_rmse = float(np.sqrt(np.mean((pos_pred - target_pos) ** 2)))

                # 姿态误差：对每轴做差并 wrap 到 [-pi, pi]
                diff_rpy = rpy_pred - target_rpy
                diff_rpy = (diff_rpy + np.pi) % (2 * np.pi) - np.pi
                ori_rmse = float(np.sqrt(np.mean(diff_rpy ** 2)))
                ori_rmse_deg = float(np.rad2deg(ori_rmse))
                # ---- 实现结束 ----

                print(f"位置测试损失 (RMSE): {pos_rmse:.6f}")
                print(f"姿态测试损失 (RMSE)(°): {ori_rmse_deg:.6f}")
                print(f"姿态测试损失 (RMSE): {ori_rmse:.6f}")

                # 更新最小误差及其对应的解 (以姿态 RMSE 为主要判据，可按需改为加权和)
                if ori_rmse < min_rpy_error:
                    min_rpy_error = ori_rmse
                    best_solution = joint_angle
            except Exception as e:
                print(f"正运动学计算出错: {e}")
    return best_solution, min_rpy_error


if __name__ == '__main__':
    cfg = load_config("/home/xumx/IoR-experiment3/run_1108/exp_6/run_args.json")  #TODO: 自己训练保存的内容
    r_arm = ikpy.chain.Chain.from_urdf_file(cfg.chain_path)
        
    upper_bounds = [link.bounds[1] for link in r_arm.links[1:-1]]  # 上界
    lower_bounds = [link.bounds[0] for link in r_arm.links[1:-1]]  # 下界

    upper = torch.tensor(upper_bounds, dtype=torch.float32, device=device)
    lower = torch.tensor(lower_bounds, dtype=torch.float32, device=device)

    hypernet = HyperNet(cfg).to(device)
    mainnet = MainNet(cfg).to(device)

    hypernet.load_state_dict(torch.load('/home/xumx/IoR-experiment3/run_1108/exp_6/best_model.pt')) #TODO: 自己训练保存的内容
    hypernet.eval()

    with MyCobotSimulator(cfg.chain_path) as sim:
        # 交互式输入目标末端姿态（位置+姿态），不输入则使用默认
        try:
            pos_str = input("请输入目标位置 x y z (米)，以空格分隔，直接回车使用默认: ").strip()
        except EOFError:
            pos_str = ""
        target_pose_np = None
        if pos_str:
            try:
                px, py, pz = [float(x) for x in pos_str.split()]  # 位置 (m)
                try:
                    rpy_str = input("请输入目标姿态 r p y (度)，以空格分隔，直接回车使用默认: ").strip()
                except EOFError:
                    rpy_str = ""
                if rpy_str:
                    rr, rp, ry = [float(x) for x in rpy_str.split()]
                    rr, rp, ry = np.deg2rad([rr, rp, ry])  # 转为弧度
                else:
                    # 若未提供姿态，使用默认姿态 0
                    rr, rp, ry = 0.0, 0.0, 0.0
                target_pose_np = np.array([[px, py, pz, rr, rp, ry]], dtype=np.float32)
                print(f"使用的目标末端姿态: 位置(m) [{px:.3f}, {py:.3f}, {pz:.3f}], 姿态(deg) [{np.rad2deg(rr):.2f}, {np.rad2deg(rp):.2f}, {np.rad2deg(ry):.2f}]")
            except Exception as e:
                print(f"解析输入失败，使用默认测试位置。错误: {e}")
                target_pose_np = None

        solution = inference(cfg, upper, lower, hypernet, mainnet, sim, input_positions=target_pose_np)

