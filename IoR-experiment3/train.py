from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
import torch
from modules.modules import *
from utils.dataset import IKDataset, IKDatasetVal
import ikpy.chain
from scipy.spatial.transform import Rotation as R
import numpy as np
import argparse
import matplotlib.pyplot as plt
import os
import json

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def read_normalization_data(): # 读取归一化数据
    # TODO 归一化数据地址填充: 使用数据生成阶段保存的文件路径 data/normalization.json
    with open('data/normalization.json','r') as f:   #这里地址由data_generator函数保存
        normalization_data = json.load(f)
    pos_min = np.array(normalization_data["pos_min"])
    pos_max = np.array(normalization_data["pos_max"])
    rpy_min = np.array(normalization_data["rpy_min"])
    rpy_max = np.array(normalization_data["rpy_max"])
    return pos_min, pos_max, rpy_min, rpy_max

def train(cfg):
    r_arm = ikpy.chain.Chain.from_urdf_file(cfg.chain_path)

    # 利用urdf文件获得关节上下界
    upper_bounds = [link.bounds[1] for link in r_arm.links[1:-1]]  # 上界
    lower_bounds = [link.bounds[0] for link in r_arm.links[1:-1]]  # 下界

    upper = torch.tensor(upper_bounds, dtype=torch.float32, device=device)
    lower = torch.tensor(lower_bounds, dtype=torch.float32, device=device)
    
    # 加载数据
    train_dataset = IKDataset(cfg.train_data_path)
    test_dataset = IKDatasetVal(cfg.test_data_path)

    train_dataloader = DataLoader(train_dataset, batch_size = cfg.batch_size, 
                                  shuffle = True, num_workers=0, pin_memory = True)
    test_dataloader = DataLoader(test_dataset, batch_size = cfg.batch_size, 
                                 shuffle = False, num_workers = 0, pin_memory = True)
    
    hypernet = HyperNet(cfg).to(device)
    mainnet = MainNet(cfg).to(device)
    optimizer = torch.optim.Adam(hypernet.parameters(), lr = cfg.lr)
    scaler = GradScaler(device=device.type)
    
    # loss数据初始化
    pos_min, pos_max, rpy_min, rpy_max = read_normalization_data()
    pos_norm = pos_max - pos_min
    rpy_norm = rpy_max - rpy_min

    train_counter, test_counter = 0, 0
    train_loss, test_loss = 0.0, 0.0
    pos_test_loss,  ori_test_loss = 0.0, 0.0

    best_test_loss = np.inf
    epochs_without_improvements = 0

    train_losses = []
    pos_losses = []
    ori_losses = []

    # 可选进度条支持
    try:
        from tqdm import tqdm  # type: ignore
    except Exception:
        tqdm = None

    for epoch in range(cfg.num_epochs):
        hypernet.train()
        train_iter = train_dataloader
        if tqdm is not None:
            train_iter = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{cfg.num_epochs}", leave=False)
        for positions, joint_angles in train_iter:
            positions = positions.to(device)
            joint_angles = joint_angles.to(device)
            output = torch.cat((torch.ones(joint_angles.shape[0], 1).to(device), joint_angles), dim = 1)

            optimizer.zero_grad()
            with autocast(device_type=device.type, dtype=torch.float16):
                predicted_weights = hypernet(positions)
                distributions, _ = mainnet(output, predicted_weights)
                losses = [-torch.mean(distributions[i].log_prob(joint_angles[:, i].unsqueeze(1))) 
                          for i in range(len(distributions))]
                # 负对数似然函数，给出已有分布，算对应点的概率密度的负对数
                loss = sum(losses)/len(losses)
                
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(optimizer)  # 取消缩放以进行梯度裁剪
                torch.nn.utils.clip_grad_norm_(hypernet.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            train_counter += 1
            train_loss += loss.item()
            
        train_losses.append(train_loss / train_counter)
        print(f"Train loss (Likelihood) {train_losses[-1]}")
        train_loss, train_counter = 0, 0
        delta = np.zeros(6)

        if epoch % 2 == 0:
            hypernet.eval()
            with torch.no_grad():
                for positions, joint_angles_gt in test_dataloader:
                    positions = positions.to(device)  # ground-truth pose (pos+rpy)
                    joint_angles_gt = joint_angles_gt.to(device)
                    predicted_weights = hypernet(positions)

                    # 为每个验证样本抽取多组候选解，选择最优误差（Best-of-K）
                    batch_size_val = positions.shape[0]
                    best_pos_rmse = torch.full((batch_size_val,), float('inf'), device=device)
                    best_ori_mae = torch.full((batch_size_val,), float('inf'), device=device)

                    for _ in range(cfg.num_solutions_validation):
                        samples, _ = mainnet.validate(torch.ones(batch_size_val, 1, device=device),
                                                       predicted_weights, lower, upper, joint_angles_gt)
                        # 将列表 [num_joints][batch] -> (batch, num_joints)
                        samples_tensor = torch.cat(samples, dim=1)  # (batch, num_joints)

                        # 前向运动学：ikpy 需要补零构造完整关节数组（若 URDF 有固定关节）
                        fk_positions = []  # (batch, 6) pos + rpy
                        for b in range(batch_size_val):
                            joint_list = samples_tensor[b].tolist()
                            # 计算正运动学
                            T = r_arm.forward_kinematics([1] + joint_list + [1])  # 前后填充固定值
                            pos_pred = T[:3, 3]
                            rot_pred = R.from_matrix(T[:3, :3]).as_euler('xyz', degrees=False)
                            fk_positions.append(np.concatenate([pos_pred, rot_pred]))
                        fk_positions = torch.tensor(fk_positions, dtype=torch.float32, device=device)

                        # Ground truth 分离
                        gt_pos = positions[:, :3]
                        gt_rpy = positions[:, 3:]
                        pred_pos = fk_positions[:, :3]
                        pred_rpy = fk_positions[:, 3:]

                        # TODO 计算归一化前的位置均方根误差（RMSE）
                        pos_rmse = torch.sqrt(torch.mean((pred_pos - gt_pos) ** 2, dim=1))  # (batch,)
                        # TODO 计算归一化前的姿态误差（绝对误差，角度差取最小包装）
                        diff_rpy = pred_rpy - gt_rpy
                        diff_rpy = (diff_rpy + np.pi) % (2 * np.pi) - np.pi  # wrap到[-pi,pi]
                        ori_mae = torch.mean(torch.abs(diff_rpy), dim=1)  # (batch,)
                        # TODO 计算归一化后的位置均方根误差（RMSE）
                        pos_rmse_norm = pos_rmse / torch.sqrt(torch.mean(torch.tensor(pos_norm, device=device) ** 2))
                        # TODO 计算归一化后的姿态误差（绝对误差）
                        ori_mae_norm = ori_mae / torch.mean(torch.tensor(rpy_norm, device=device).abs())
                        # TODO 计算总误差（这里采用 Best-of-K: 选择K次采样中最小的原始误差；归一化误差用于日志）

                        # 更新最优（Best-of-K）误差
                        better_pos_mask = pos_rmse < best_pos_rmse
                        best_pos_rmse = torch.where(better_pos_mask, pos_rmse, best_pos_rmse)
                        better_ori_mask = ori_mae < best_ori_mae
                        best_ori_mae = torch.where(better_ori_mask, ori_mae, best_ori_mae)

                        # 累加测试误差（以原始尺度为主）
                    # 累加 batch 级别平均误差
                    batch_pos_mean = torch.mean(best_pos_rmse)
                    batch_ori_mean = torch.mean(best_ori_mae)
                    # 总误差可加权，这里简单相加，也可以根据需要调整权重
                    batch_total = batch_pos_mean + batch_ori_mean

                    pos_test_loss += batch_pos_mean.item()
                    ori_test_loss += batch_ori_mean.item()
                    test_loss += batch_total.item()
                    test_counter += 1
                
            final_test_loss = test_loss / test_counter
            pos_losses.append(pos_test_loss / test_counter)
            ori_losses.append(ori_test_loss / test_counter)
            print(f"Position test loss (RMSE){pos_losses[-1]}")
            # 这里的姿态误差使用 MAE（绝对误差）
            print(f"Orientation test loss (MAE){ori_losses[-1]}")
            print()

            test_loss, test_counter = 0, 0
            pos_test_loss, ori_test_loss = 0, 0

            plt.plot(range(len(train_losses)), train_losses, label = 'train')
            plt.savefig(f'{cfg.exp_dir}/train_plot.png')
            plt.clf()
            plt.plot(range(len(pos_losses)), pos_losses, label = 'pos_test')
            plt.savefig(f'{cfg.exp_dir}/pos_test_plot.png')
            plt.clf()
            plt.plot(range(len(ori_losses )), ori_losses, label = 'rpy_test')
            plt.savefig(f'{cfg.exp_dir}/rpy_test_plot.png')
            plt.clf()

            torch.save(hypernet.state_dict(), f'{cfg.exp_dir}/last_model.pt')
            torch.save(optimizer.state_dict(), f'{cfg.exp_dir}/last_optimizer.pt')

            if final_test_loss < best_test_loss:
                # TODO 实现模型更新和早停止(best_test_loss, epochs_without_improvements)
                best_test_loss = final_test_loss
                epochs_without_improvements = 0
                torch.save(hypernet.state_dict(), f'{cfg.exp_dir}/best_model.pt')
                torch.save(optimizer.state_dict(), f'{cfg.exp_dir}/best_optimizer.pt')
                with open(f'{cfg.exp_dir}/best_test_loss.txt', 'a+') as f:
                    f.write(f'Epoch {epoch} - total test loss: {final_test_loss:.6f}, pos test loss: {pos_losses[-1]:.6f}, rpy test loss: {ori_losses[-1]:.6f} \n')
            else:
                # TODO 实现训练早停止，早停止参数为cfg.early_stopping_epochs
                epochs_without_improvements += 1
                print(f"No improvement for {epochs_without_improvements} epoch(s). Early stop trigger at {cfg.early_stopping_epochs}.")
                if epochs_without_improvements >= cfg.early_stopping_epochs:
                    print("Early stopping activated.")
                    break

def create_exp_dir(cfg):
    if not os.path.exists(cfg.exp_dir):
        os.mkdir(cfg.exp_dir)
    existing_dirs = os.listdir(cfg.exp_dir)
    if existing_dirs:
        sorted_dirs = sorted(existing_dirs, key=lambda x : int(x.split('_')[1]))
        last_exp_num = int(sorted_dirs[-1].split('_')[1])
        exp_name = f"{cfg.exp_dir}/exp_{last_exp_num + 1}"
    else:
        exp_name = f"{cfg.exp_dir}/exp_0"
    os.makedirs(exp_name)
    with open(f'{exp_name}/run_args.json', 'w+') as f:
        json.dump(cfg.__dict__, f, indent=2)
    return exp_name

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--chain-path', type=str, default="arm_files/new_mycobot_pro_320_pi_2022.urdf", help='urdf chain path')     #TODO
    parser.add_argument('--train-data-path', type=str, default="data/train_2500000.hdf5", help='urdf chain path')       #TODO
    parser.add_argument('--test-data-path', type=str, default='data/test_5000.hdf5', help='urdf chain path')           #TODO
    parser.add_argument('--num-joints', type=int, default=6, help='number of joints of the kinematic chain')                #TODO
    
    #以下为可以修改优化的超参数
    parser.add_argument('--early-stopping-epochs', type=int, default=30, help='number of epochs without improvement to trigger end of training') 
    parser.add_argument('--hypernet-input-dim', type=int, default=6, help='number of input to the hypernetwork (f)')
    parser.add_argument('--lr', type=float, default=0.002, help='learning rate')
    parser.add_argument('--num-epochs', type=int, default=200, help='number of training epochs')
    parser.add_argument('--num-solutions-validation', type=int, default=5, help='solutions number')
    parser.add_argument('--batch-size', type=int, default=1024, help='batch size')
    parser.add_argument('--embedding-dim', type=int, default=256, help='embedding dimension')
    parser.add_argument('--hypernet-hidden-size', type=int, default=1024, help='hypernetwork (f) number of neurons in hidden layer')
    parser.add_argument('--hypernet-num-hidden-layers', type=int, default=2, help='hypernetwork  (f) number of hidden layers')
    parser.add_argument('--jointnet-hidden-size', type=int, default=256, help='jointnet (g) number of neurons in hidden layer')
    parser.add_argument('--num-gaussians', type=int, default=60, help='number of gaussians for mixture . default=1 no mixture')
    
    parser.add_argument('--with-orientation', action='store_true', default=True, help='Whether to include orientation information')
    parser.add_argument('--grad-clip', type=int, default=1, help='clip norm of gradient')
    parser.add_argument('--exp_dir', type=str, default='runs_newjoint', help='folder path name to save the experiment')
    parser.add_argument('--jointnet-layers', nargs='+', type=int, default=[4,4,3,3,2,2],
                    help='per-joint layer counts for JointNetTemplate')

    parser.set_defaults()
    cfg = parser.parse_args()

    cfg.jointnet_output_dim = cfg.num_gaussians * 2 + cfg.num_gaussians if cfg.num_gaussians != 1 else 2

    full_exp_dir = create_exp_dir(cfg) #这里已经将cfg文件保存，用于后续直接调用

    cfg.exp_dir = full_exp_dir

    train(cfg)
