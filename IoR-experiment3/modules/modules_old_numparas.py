from torch import nn
import torch
from torch.distributions import Normal
from torch import distributions as D
from torch.distributions.mixture_same_family import MixtureSameFamily
import torch.nn.functional as F
from modules.sparsemax import *
import matplotlib.pyplot as plt

class ProjectionHead(nn.Module):
    def __init__(self, in_dim, out_dim, nlayers = 1):
        super(ProjectionHead, self).__init__()

        self.head = nn.Sequential()
        for i in range(nlayers - 1):
            """
             TODO: 利用nn.Sequential的add_module函数，参考下一行输出层，实现mlp，
                   对每一个i,添加一个名为linear_{i}的线性层和relu_{i}的非线性层,其中线性层的输入输出维度均为in_dim
            """
            # 按指导添加线性层和激活层（隐藏层）add_module(name, module)
            self.head.add_module(f"linear_{i}", nn.Linear(in_dim, in_dim))
            self.head.add_module(f"relu_{i}", nn.ReLU())
        # 实现输出层
        self.head.add_module(f"linear_final", nn.Linear(in_dim, out_dim))

    def forward(self, x):
        return self.head(x)

class MultiHeadLinearProjection(nn.Module):
    def __init__(self, in_dim, output_size, nlayers=1):
        super(MultiHeadLinearProjection, self).__init__()
        self.linears = nn.ModuleList()
        for i in output_size: #output_size是一个列表，每个元素都是mlp要把features转换成的维度
            self.linears.append(ProjectionHead(in_dim, i, nlayers))
        
    def forward(self, features):
        out = []
        for head in self.linears:
            out += [head(features) / (features.shape[1]**0.5)] #缩放因子，防止特征维度过大导致数值不稳定
        return out #输出所有所需维度，一个列表
    
class HyperNet_old(nn.Module):
    def __init__(self, cfg):
        super(HyperNet_old, self).__init__()
        self.num_joints = cfg.num_joints
        self.hidden_layer_sizes = [cfg.hypernet_hidden_size] * cfg.hypernet_num_hidden_layers #[value] * n 是 Python 的列表重复操作，会创建一个长度为 n 的新列表，每个元素都是 value
        dims = [cfg.hypernet_input_dim] + self.hidden_layer_sizes
        
        self.feature_net = nn.Sequential()
        for i in range(len(dims)-1):
            """
            TODO:
            在每次循环中：
            参考ProjectionHead中self.head，创建一个新的 nn.Sequential()子容器
            向子容器中添加以下三个组件（按顺序）：
            nn.BatchNorm1d(dims[i])- 批归一化层，输入维度为当前层的维度
            nn.Linear(dims[i], dims[i+1])- 全连接层，输入维度是当前层，输出维度是下一层
            nn.ReLU()- ReLU激活函数
            将这个子容器添加到 self.feature_net中
            添加方法参考下一行在循环结束后，单独添加最后的输出层
            """
            # 按指导构建子模块并加入到 feature_net
            block = nn.Sequential()
            block.add_module(f"bn_{i}", nn.BatchNorm1d(dims[i]))
            block.add_module(f"linear_{i}", nn.Linear(dims[i], dims[i+1]))
            block.add_module(f"relu_{i}", nn.ReLU())
            self.feature_net.add_module(f"block_{i}", block)

        # 在循环结束后，单独添加最后的输出层
        self.feature_net.add_module("linear_out", nn.Linear(dims[-1], cfg.embedding_dim))

        num_parameters_list = []
        for i in range(1, self.num_joints + 1):
            num_parameters_list += [cfg.jointnet_hidden_size * i,
                                    cfg.jointnet_hidden_size,
                                    cfg.jointnet_hidden_size * cfg.jointnet_output_dim,
                                    cfg.jointnet_output_dim]
        self.projection = MultiHeadLinearProjection(cfg.embedding_dim, num_parameters_list, 1)

    def forward(self, inputs):
        features = self.feature_net(inputs)
        weights = self.projection(features)
        return weights

class HyperNet(nn.Module):
    """
    新的 HyperNet: 将输入拆分为位置 (x,y,z) 与姿态 (r,p,y) 两部分, 分别经过独立的 MLP 分支提取特征,
    然后拼接并通过融合全连接层得到最终 embedding, 再通过多头投影生成 JointNet 所需权重参数。

    结构:
      pos_net:  [3] -> hidden -> ... -> hidden -> pos_feat (embedding_dim_part)
      ori_net:  [3] -> hidden -> ... -> hidden -> ori_feat (embedding_dim_part)
      fusion:  concat(pos_feat, ori_feat) -> Linear -> embedding_dim
      projection: MultiHeadLinearProjection(embedding_dim, num_parameters_list)

    若 embedding_dim 为奇数, 位置分支获得 floor(dim/2), 姿态分支获得剩余。
    """
    def __init__(self, cfg):
        super(HyperNet, self).__init__()
        self.num_joints = cfg.num_joints
        self.hidden_layer_sizes = [cfg.hypernet_hidden_size] * cfg.hypernet_num_hidden_layers
        self.embedding_dim = cfg.embedding_dim

        # 计算两个分支的输出维度
        self.pos_out_dim = self.embedding_dim // 2
        self.ori_out_dim = self.embedding_dim - self.pos_out_dim

        # 构建位置分支
        pos_dims = [3] + self.hidden_layer_sizes
        self.pos_net = nn.Sequential()
        for i in range(len(pos_dims) - 1):
            block = nn.Sequential()
            block.add_module(f"pos_bn_{i}", nn.BatchNorm1d(pos_dims[i]))
            block.add_module(f"pos_linear_{i}", nn.Linear(pos_dims[i], pos_dims[i+1]))
            block.add_module(f"pos_relu_{i}", nn.ReLU())
            self.pos_net.add_module(f"pos_block_{i}", block)
        self.pos_net.add_module("pos_out", nn.Linear(pos_dims[-1], self.pos_out_dim))

        # 构建姿态分支
        ori_dims = [3] + self.hidden_layer_sizes
        self.ori_net = nn.Sequential()
        for i in range(len(ori_dims) - 1):
            block = nn.Sequential()
            block.add_module(f"ori_bn_{i}", nn.BatchNorm1d(ori_dims[i]))
            block.add_module(f"ori_linear_{i}", nn.Linear(ori_dims[i], ori_dims[i+1]))
            block.add_module(f"ori_relu_{i}", nn.ReLU())
            self.ori_net.add_module(f"ori_block_{i}", block)
        self.ori_net.add_module("ori_out", nn.Linear(ori_dims[-1], self.ori_out_dim))

        # 融合层: 将拼接后的特征映射回 embedding_dim
        self.fusion = nn.Linear(self.embedding_dim, self.embedding_dim)

        # 生成每个关节的参数形状列表 (与旧实现保持一致)
        num_parameters_list = []
        for i in range(1, self.num_joints + 1):
            # [i,hidden_size]是输入层的矩阵，i是前i个关节的角度信息，投影到hidden_size维
            num_parameters_list += [cfg.jointnet_hidden_size * i,
                                    cfg.jointnet_hidden_size,
                                    cfg.jointnet_hidden_size * cfg.jointnet_output_dim,
                                    cfg.jointnet_output_dim]
        self.projection = MultiHeadLinearProjection(self.embedding_dim, num_parameters_list, 1)

    def forward(self, inputs):
        # 拆分位置与姿态 (假设输入维度为 6: [x,y,z,r,p,y])
        pos = inputs[:, :3]
        ori = inputs[:, 3:6]
        pos_feat = self.pos_net(pos)
        ori_feat = self.ori_net(ori)
        merged = torch.cat([pos_feat, ori_feat], dim=1)
        fused = self.fusion(merged)
        weights = self.projection(fused)
        return weights

class JointNetTemplate(nn.Module):
    # 写死了weights就是有4个元素，line135那4个，求关节角的2层mlp的权重和偏置
    # 计算i维输入（前i个关节角构成的向量）经过2层mlp后的输出
    def __init__(self, cfg):
        super(JointNetTemplate, self).__init__()
        self.hidden_layer_size = cfg.jointnet_hidden_size
        self.output_dim = cfg.jointnet_output_dim

    def forward(self, input, weights):
        if input.shape[1] == 1:
            out = input * weights[0] + weights[1]
        else:
            out = torch.bmm(input.unsqueeze(1), weights[0].reshape(weights[0].shape[0], input.shape[1], self.hidden_layer_size)).squeeze(1) + weights[1]
        out = torch.relu(out)
        out = torch.bmm(out.unsqueeze(1), weights[2].reshape(weights[2].shape[0], self.hidden_layer_size, self.output_dim)).squeeze(1) + weights[3]
        return out
    
class MainNet(nn.Module):
    def __init__(self, cfg):
        super(MainNet, self).__init__()
        self.num_joints = cfg.num_joints
        self.num_gaussians = cfg.num_gaussians
        self.joint_template = JointNetTemplate(cfg)

    def _create_distribution(self, out):
        """
        创建混合高斯分布
        1. 理解输入输出
        输入参数 out: 神经网络的输出张量，形状为 (batch_size, num_gaussians*3)
        前 num_gaussians个值表示各个高斯分布的均值
        接下来的 num_gaussians个值表示各个高斯分布的对数方差(需要取指数得到方差)
        最后 num_gaussians个值表示混合权重(当 num_gaussians > 1时)

        2. 计算混合权重
        如果 self.num_gaussians == 1:
        创建一个全1的张量作为权重,形状为 (batch_size, 1)
        使用 torch.ones(out.shape[0], 1, device=out.device)
        如果 self.num_gaussians > 1:
        从 out中提取权重部分:out[:, self.num_gaussians*2:]
        使用 Sparsemax()激活函数处理权重(确保权重和为1)
        调用 forward方法:Sparsemax().forward(...)

        3. 创建混合分布
        使用 D.Categorical创建混合权重分布:
        参数:selection_weights(上一步计算的权重)

        4. 创建高斯分量
        从 out中提取均值部分(参考从 out中提取权重部分:out[:, self.num_gaussians*2:])
        添加一个维度：.unsqueeze(2)使其形状变为 (batch_size, num_gaussians, 1)
        从 out中提取对数方差部分同上
        添加一个维度：.unsqueeze(2)
        取指数得到方差：.exp()
        添加一个小常数避免数值不稳定：+ 1e-7

        使用 D.Normal创建高斯分布:
        参数1:均值张量
        参数2:方差张量

        使用 D.Independent包装高斯分布:
        comp = D.Independent(上一步创建的高斯分布, 1) 这里1表示将最后一个维度视为事件维度

        5. 组合分布
        使用 MixtureSameFamily将混合权重分布和高斯分量组合:
        参数1:mix(混合权重分布)
        参数2:comp(高斯分量)
        6. 返回结果
        混合高斯分布
        混合权重
        """
        selection_weights = None
        dist = None 
        # 根据输出向量拆分均值、方差（由对数方差计算）以及混合权重
        g = self.num_gaussians
        batch = out.shape[0]

        if g == 1:
            # 形状：(batch, 2) -> [mean, logvar]
            means = out[:, :1].unsqueeze(2)  # (batch, 1, 1)
            logvars = out[:, 1:2].unsqueeze(2)
            var = logvars.exp() + 1e-7
            std = torch.sqrt(var)
            selection_weights = torch.ones(batch, 1, device=out.device)
        else:
            # 形状：(batch, 3g) -> [means(g), logvars(g), logits(g)]
            means = out[:, :g].unsqueeze(2)               # (batch, g, 1)
            logvars = out[:, g:2*g].unsqueeze(2)          # (batch, g, 1)
            weight_logits = out[:, 2*g:2*g+g]             # (batch, g)
            var = logvars.exp() + 1e-7
            std = torch.sqrt(var)
            # 使用 Sparsemax 以获得归一化选择权重
            selection_weights = Sparsemax().forward(weight_logits)

        # 构造分量高斯，并作为独立分布（最后一维为事件维度）
        comp = D.Independent(D.Normal(means, std), 1)
        # 混合权重分布
        mix = D.Categorical(probs=selection_weights)
        # 组合成混合高斯分布
        dist = MixtureSameFamily(mix, comp)
        return dist, selection_weights

    def forward(self, x, weights):
        x = x.unsqueeze(2)
        distributions, selection = [], []
        for i in range(x.shape[1] - 1):
            out = self.joint_template(x[:, :i + 1].squeeze(2), weights[4 * i : 4 * i + 4])
            dist, sel = self._create_distribution(out)
            distributions.append(dist)
            selection.append(sel)

        return distributions, selection
    
    def validate(self, x, weights, lower, upper, init_joint_angles = None):
        samples, distributions = [], []

        curr_input = x[:, 0].unsqueeze(1)
        for i in range(self.num_joints):
            out = self.joint_template(curr_input, weights[4*i: 4*i+4])
            dist, _ = self._create_distribution(out)
            distributions.append(dist)

            # 采样并限制在上下界内
            sample = dist.sample()
            sample = torch.clamp(sample, min=lower[i], max=upper[i])

            if init_joint_angles is not None:
                """
                TODO :
                在有初始关节角度的情况下实现拒绝采样
                即：在一定步数内, 如果采样值与初始角度距离过远则直接拒绝, 再次采样
                注意这里每次抽样值都只是第i个关节角度
                """
                # 简单拒绝采样：若偏离初始角度超过阈值则重采，最多尝试若干次
                max_tries = 20
                max_dev = 15.0 * 3.141592653589793 / 180.0  # 15 度（弧度）
                target = init_joint_angles[:, i].unsqueeze(1)
                tries = 0
                mask = (torch.abs(sample - target) > max_dev)
                while mask.any() and tries < max_tries:
                    new_sample = dist.sample()
                    new_sample = torch.clamp(new_sample, min=lower[i], max=upper[i])
                    sample = torch.where(mask, new_sample, sample)
                    mask = (torch.abs(sample - target) > max_dev)
                    tries += 1
            curr_input = torch.cat((curr_input, sample), dim = 1)
            samples.append(sample)
            # 不重复追加 dist（已在本关节开始时追加）

        return samples, distributions






