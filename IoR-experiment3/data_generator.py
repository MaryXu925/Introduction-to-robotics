import numpy as np
import os
import h5py
import json
import ikpy.chain
from utils.simulator import MyCobotSimulator

# 可选进度条支持：若未安装 tqdm，将自动退化为周期性进度打印
try:
    from tqdm import tqdm  # type: ignore
except Exception:  # ImportError 或其它异常时均忽略
    tqdm = None

def generate_dataset(sim: MyCobotSimulator, output_path, num_samples):
    r_arm = ikpy.chain.Chain.from_urdf_file(sim.urdf_path)

    # 利用urdf文件获取关节上下限
    upper = np.array([link.bounds[1] for link in r_arm.links[1:-1]])
    lower = np.array([link.bounds[0] for link in r_arm.links[1:-1]])
    
    input = []
    output = []
    number = 0

    iterator = range(num_samples)
    if tqdm is not None:
        iterator = tqdm(range(num_samples), desc=f"Generating {os.path.basename(output_path)}", unit="sample")

    for i in iterator:
        joint_angles = (upper - lower) * np.random.rand(len(upper)) + lower
        if sim.check_collision(joint_angles):                    #自碰撞检测
            number += 1
            continue

        T = sim.forward_kinematics(joint_angles)                  #在sim里实现正运动学和获取位姿
        pose = np.concatenate([sim.get_pos(), sim.get_rpy()])

        input.append(joint_angles)
        output.append(pose)

        # 若无 tqdm，周期性打印简单进度
        if tqdm is None:
            step = max(1, num_samples // 50)  # 约每 2% 打印一次
            if (i + 1) % step == 0 or (i + 1) == num_samples:
                processed = i + 1
                pct = int(processed * 100 / num_samples)
                print(f"Progress: {processed}/{num_samples} ({pct}%) | saved: {len(input)} | skipped: {number}")

    print("跳过解数量：", number)
    print("保存解数量：", num_samples - number)
    input = np.array(input)
    output = np.array(output)

    # 确保输出目录存在
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with h5py.File(output_path, 'w') as f:
        f.create_dataset('inputs', data = input)
        f.create_dataset('results', data = output)

    return output

def save_normalization_data(results, output_json_path):# TODO: 记住归一化数据保存位置
    # 保存归一化数据，这里保存的归一化数据是为了后续同时计算位置和姿态的误差
    results = np.array(results)
    normalization_data = {
        "pos_min": results[:, :3].min(axis=0).tolist(),
        "pos_max": results[:, :3].max(axis=0).tolist(),
        "rpy_min": results[:, 3:].min(axis=0).tolist(),
        "rpy_max": results[:, 3:].max(axis=0).tolist(),
    }
    # 确保保存归一化数据的目录存在
    out_dir = os.path.dirname(output_json_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_json_path, 'w') as f:
        json.dump(normalization_data, f, indent=4)

if __name__ == "__main__":
    URDF_PATH = "/home/xumx/IoR-experiment3/arm_files/new_mycobot_pro_320_pi_2022.urdf"     # TODO

    TRAIN_SAMPLES = 2500000   # TODO
    TEST_SAMPLES = 5000        # TODO

    TRAIN_PATH = f"data/train_{TRAIN_SAMPLES}.hdf5"  # TODO
    TEST_PATH = f"data/test_{TEST_SAMPLES}.hdf5"     # TODO 数据保存地址，保存格式为.hdf5文件

    with MyCobotSimulator(URDF_PATH) as sim:
        train_results = generate_dataset(sim, TRAIN_PATH, TRAIN_SAMPLES)
        test_results = generate_dataset(sim, TEST_PATH, TEST_SAMPLES)

        save_normalization_data(train_results, "data/normalization.json")
        print("✅ 数据生成完成")
