from torch import nn
import torch
from torch.distributions import Normal
from torch import distributions as D
from torch.distributions.mixture_same_family import MixtureSameFamily
import torch.nn.functional as F
from modules.sparsemax import *
import matplotlib.pyplot as plt

# -----------------------------
# ProjectionHead / MultiHeadLinearProjection
# -----------------------------
class ProjectionHead(nn.Module):
    def __init__(self, in_dim, out_dim, nlayers = 1):
        super(ProjectionHead, self).__init__()
        self.head = nn.Sequential()
        for i in range(nlayers - 1):
            # 隐藏层：in_dim -> in_dim
            self.head.add_module(f"linear_{i}", nn.Linear(in_dim, in_dim))
            self.head.add_module(f"relu_{i}", nn.ReLU())
        # 输出层： in_dim -> out_dim
        self.head.add_module(f"linear_final", nn.Linear(in_dim, out_dim))

    def forward(self, x):
        return self.head(x)

class MultiHeadLinearProjection(nn.Module):
    def __init__(self, in_dim, output_size, nlayers=1):
        """
        output_size: list of integers (每个 head 输出的长度)
        """
        super(MultiHeadLinearProjection, self).__init__()
        self.linears = nn.ModuleList()
        for out_dim in output_size:
            self.linears.append(ProjectionHead(in_dim, out_dim, nlayers))
        
    def forward(self, features):
        """
        features: (batch, embedding_dim)
        返回: list of tensors, 每个 tensor 形状 (batch, out_dim_for_that_head)
        """
        out = []
        scale = (features.shape[1] ** 0.5) if features.shape[1] > 0 else 1.0
        for head in self.linears:
            out.append(head(features) / scale)
        return out

# -----------------------------
# Helper: 根据每关节层数生成 num_parameters_list
# -----------------------------
def make_num_parameters_list_per_joint(num_joints, joint_layers, hidden_size, output_dim):
    """
    joint_layers: list, 每个关节层数，例如 [4,4,3,3,2,2]
    返回: 扁平化参数长度列表，顺序按关节、按层（W_flat, b_flat, W_flat, b_flat, ...）
    """
    if len(joint_layers) < num_joints:
        raise ValueError("joint_layers length must be >= num_joints")
    lst = []
    for j in range(num_joints):
        in_dim = j + 1
        nlayers = joint_layers[j]
        for l in range(nlayers):
            if l == 0:
                W_len = in_dim * hidden_size
                b_len = hidden_size
            elif l == nlayers - 1:
                W_len = hidden_size * output_dim
                b_len = output_dim
            else:
                W_len = hidden_size * hidden_size
                b_len = hidden_size
            lst.append(W_len)
            lst.append(b_len)
    return lst

# -----------------------------
# HyperNet_old (保留兼容)
# -----------------------------
class HyperNet_old(nn.Module):
    def __init__(self, cfg):
        super(HyperNet_old, self).__init__()
        self.num_joints = cfg.num_joints
        self.hidden_layer_sizes = [cfg.hypernet_hidden_size] * cfg.hypernet_num_hidden_layers
        dims = [cfg.hypernet_input_dim] + self.hidden_layer_sizes
        
        self.feature_net = nn.Sequential()
        for i in range(len(dims)-1):
            block = nn.Sequential()
            block.add_module(f"bn_{i}", nn.BatchNorm1d(dims[i]))
            block.add_module(f"linear_{i}", nn.Linear(dims[i], dims[i+1]))
            block.add_module(f"relu_{i}", nn.ReLU())
            self.feature_net.add_module(f"block_{i}", block)

        self.feature_net.add_module("linear_out", nn.Linear(dims[-1], cfg.embedding_dim))

        # joint_layers：来自 cfg 或默认
        if hasattr(cfg, "jointnet_layers"):
            joint_layers = cfg.jointnet_layers[:self.num_joints]
        else:
            default = [4,4,3,3,2,2]
            joint_layers = default[:self.num_joints] + [2] * max(0, self.num_joints - len(default))

        num_parameters_list = make_num_parameters_list_per_joint(self.num_joints, joint_layers, cfg.jointnet_hidden_size, cfg.jointnet_output_dim)
        self.projection = MultiHeadLinearProjection(cfg.embedding_dim, num_parameters_list, 1)

    def forward(self, inputs):
        features = self.feature_net(inputs)
        weights = self.projection(features)
        return weights

# -----------------------------
# HyperNet (新版) — pos/ori branch, fusion, projection
# -----------------------------
class HyperNet(nn.Module):
    def __init__(self, cfg):
        super(HyperNet, self).__init__()
        self.num_joints = cfg.num_joints
        self.hidden_layer_sizes = [cfg.hypernet_hidden_size] * cfg.hypernet_num_hidden_layers
        self.embedding_dim = cfg.embedding_dim

        # pos/ori branch dims
        self.pos_out_dim = self.embedding_dim // 2
        self.ori_out_dim = self.embedding_dim - self.pos_out_dim

        # pos_net
        pos_dims = [3] + self.hidden_layer_sizes
        self.pos_net = nn.Sequential()
        for i in range(len(pos_dims) - 1):
            block = nn.Sequential()
            block.add_module(f"pos_bn_{i}", nn.BatchNorm1d(pos_dims[i]))
            block.add_module(f"pos_linear_{i}", nn.Linear(pos_dims[i], pos_dims[i+1]))
            block.add_module(f"pos_relu_{i}", nn.ReLU())
            self.pos_net.add_module(f"pos_block_{i}", block)
        self.pos_net.add_module("pos_out", nn.Linear(pos_dims[-1], self.pos_out_dim))

        # ori_net
        ori_dims = [3] + self.hidden_layer_sizes
        self.ori_net = nn.Sequential()
        for i in range(len(ori_dims) - 1):
            block = nn.Sequential()
            block.add_module(f"ori_bn_{i}", nn.BatchNorm1d(ori_dims[i]))
            block.add_module(f"ori_linear_{i}", nn.Linear(ori_dims[i], ori_dims[i+1]))
            block.add_module(f"ori_relu_{i}", nn.ReLU())
            self.ori_net.add_module(f"ori_block_{i}", block)
        self.ori_net.add_module("ori_out", nn.Linear(ori_dims[-1], self.ori_out_dim))

        # fusion
        self.fusion = nn.Linear(self.embedding_dim, self.embedding_dim)

        # get joint_layers from cfg or default
        if hasattr(cfg, "jointnet_layers"):
            joint_layers = cfg.jointnet_layers[:self.num_joints]
        else:
            default = [4,4,3,3,2,2]
            joint_layers = default[:self.num_joints] + [2] * max(0, self.num_joints - len(default))
        self.joint_layers = joint_layers  # save for external reference if needed

        # generate num_parameters_list and projection heads
        num_parameters_list = make_num_parameters_list_per_joint(self.num_joints, joint_layers, cfg.jointnet_hidden_size, cfg.jointnet_output_dim)
        self.projection = MultiHeadLinearProjection(self.embedding_dim, num_parameters_list, 1)

    def forward(self, inputs):
        pos = inputs[:, :3]
        ori = inputs[:, 3:6]
        pos_feat = self.pos_net(pos)
        ori_feat = self.ori_net(ori)
        merged = torch.cat([pos_feat, ori_feat], dim=1)
        fused = self.fusion(merged)
        weights = self.projection(fused)
        return weights

# -----------------------------
# JointNetTemplate (通用版，支持任意层数)
# -----------------------------
class JointNetTemplate(nn.Module):
    def __init__(self, cfg):
        super(JointNetTemplate, self).__init__()
        self.hidden_layer_size = cfg.jointnet_hidden_size
        self.output_dim = cfg.jointnet_output_dim

    def forward(self, input, weights):
        """
        input: (batch, in_dim)
        weights: list of tensors [W_flat, b_flat, W_flat, b_flat, ...] for one joint
                 each tensor shape: (batch, flat_len)
        returns: (batch, output_dim)
        """
        batch = input.shape[0]
        current = input  # (batch, in_dim)
        current_dim = current.shape[1]

        if len(weights) == 0:
            raise RuntimeError("Empty weights passed to JointNetTemplate")

        if len(weights) % 2 != 0:
            raise RuntimeError("weights length must be even (pairs of W_flat, b_flat)")

        nlayers = len(weights) // 2

        for l in range(nlayers):
            W_flat = weights[2 * l]     # expected shape (batch, W_len)
            b_flat = weights[2 * l + 1] # expected shape (batch, b_len)

            # determine out_dim for this layer
            if l == nlayers - 1:
                out_dim = self.output_dim
            else:
                out_dim = self.hidden_layer_size

            # expected W_len per batch
            expected_W_len = current_dim * out_dim

            # check W_flat shape: it should be (batch, expected_W_len)
            if W_flat.dim() != 2:
                raise RuntimeError(f"W_flat must be 2D tensor (batch, flat_len), got dim={W_flat.dim()}")
            got_W_len = W_flat.shape[1]
            if got_W_len != expected_W_len:
                # give a clear error with context to debug num_parameters_list
                raise RuntimeError(
                    f"W_flat length mismatch for layer {l}: expected {expected_W_len} (in_dim={current_dim} * out_dim={out_dim}), "
                    f"but got {got_W_len}. batch={batch}. Check cfg.jointnet_layers, cfg.jointnet_hidden_size and projection heads."
                )

            # reshape and compute
            W = W_flat.view(batch, current_dim, out_dim)  # (batch, in_dim, out_dim)
            b = b_flat.view(batch, 1, out_dim)            # (batch, 1, out_dim)

            current = torch.bmm(current.unsqueeze(1), W).squeeze(1) + b.squeeze(1)  # (batch, out_dim)
            if l != nlayers - 1:
                current = torch.relu(current)

            current_dim = out_dim

        return current  # (batch, output_dim)

# -----------------------------
# MainNet (dynamic slicing by per-joint layers)
# -----------------------------
class MainNet(nn.Module):
    def __init__(self, cfg):
        super(MainNet, self).__init__()
        self.num_joints = cfg.num_joints
        self.num_gaussians = cfg.num_gaussians
        self.joint_template = JointNetTemplate(cfg)

        # read joint_layers (ensure it's length num_joints)
        if hasattr(cfg, "jointnet_layers"):
            self.joint_layers = cfg.jointnet_layers[:self.num_joints]
        else:
            default = [4,4,3,3,2,2]
            self.joint_layers = default[:self.num_joints] + [2] * max(0, self.num_joints - len(default))

        self.step_sizes = [2 * nl for nl in self.joint_layers]

    def _create_distribution(self, out):
        """
        out: (batch, output_dim) where output_dim depends on cfg.num_gaussians:
             if num_gaussians == 1: expect at least 2 values [mean, logvar]
             else expect 3*g values: [means(g), logvars(g), logits(g)]
        """
        g = self.num_gaussians
        batch = out.shape[0]

        if g == 1:
            means = out[:, :1].unsqueeze(2)   # (batch,1,1)
            logvars = out[:, 1:2].unsqueeze(2)
            var = logvars.exp() + 1e-7
            std = torch.sqrt(var)
            selection_weights = torch.ones(batch, 1, device=out.device)
        else:
            means = out[:, :g].unsqueeze(2)           # (batch,g,1)
            logvars = out[:, g:2*g].unsqueeze(2)      # (batch,g,1)
            weight_logits = out[:, 2*g:3*g]           # (batch,g)  (use 3*g slice to be explicit)
            var = logvars.exp() + 1e-7
            std = torch.sqrt(var)
            selection_weights = Sparsemax().forward(weight_logits)

        comp = D.Independent(D.Normal(means, std), 1)
        mix = D.Categorical(probs=selection_weights)
        dist = MixtureSameFamily(mix, comp)
        return dist, selection_weights

    def forward(self, x, weights):
        """
        x: (batch, seq_len) where seq_len typically num_joints+1 as in your pipeline (first column ones)
        weights: list[tensor] of projection outputs in the order produced by HyperNet.projection
        """
        # ensure x is 3D like original code expected (they did x = x.unsqueeze(2) earlier)
        if x.dim() == 2:
            x_proc = x.unsqueeze(2)
        else:
            x_proc = x

        distributions = []
        selection = []

        ptr = 0
        num_iter = x_proc.shape[1] - 1  # follow original behavior
        for i in range(num_iter):
            if i >= len(self.step_sizes):
                raise RuntimeError(f"MainNet iteration {i} >= configured joints {len(self.step_sizes)}. Check cfg.num_joints and jointnet_layers.")
            step = self.step_sizes[i]
            w_slice = weights[ptr: ptr + step]
            if len(w_slice) != step:
                raise RuntimeError(f"Weight slice length mismatch for joint {i}: expected {step}, got {len(w_slice)}. ptr={ptr}")
            ptr += step

            in_pref = x_proc[:, :i + 1].squeeze(2)  # (batch, i+1)
            out = self.joint_template(in_pref, w_slice)  # (batch, output_dim)
            dist, sel = self._create_distribution(out)
            distributions.append(dist)
            selection.append(sel)

        return distributions, selection

    def validate(self, x, weights, lower, upper, init_joint_angles = None):
        """
        Sequential sampling with optional rejection around init_joint_angles.
        lower/upper: lists or tensors length num_joints (device agnostic)
        """
        batch = x.shape[0]
        ptr = 0
        samples = []
        distributions = []

        curr_input = x[:, 0].unsqueeze(1)  # (batch,1)
        for i in range(self.num_joints):
            step = self.step_sizes[i]
            w_slice = weights[ptr: ptr + step]
            if len(w_slice) != step:
                raise RuntimeError(f"Weight slice length mismatch in validate for joint {i}: expected {step}, got {len(w_slice)}")
            ptr += step

            out = self.joint_template(curr_input, w_slice)
            dist, _ = self._create_distribution(out)
            distributions.append(dist)

            # sample and normalize shape to (batch,1)
            sample = dist.sample()
            if isinstance(sample, tuple):
                sample = sample[0]
            # collapse trailing event dim(s)
            if sample.dim() > 1:
                # some shapes: (batch,1,1) or (batch,1) etc. We want (batch,1)
                sample = sample.view(batch, -1)[:, 0].unsqueeze(1)
            else:
                sample = sample.unsqueeze(1)

            sample = torch.clamp(sample, min=lower[i], max=upper[i])

            if init_joint_angles is not None:
                max_tries = getattr(self, "reject_tries", 20)
                max_dev = getattr(self, "reject_max_dev", 15.0 * 3.141592653589793 / 180.0)
                target = init_joint_angles[:, i].unsqueeze(1)
                tries = 0
                mask = (torch.abs(sample - target) > max_dev)
                while mask.any() and tries < max_tries:
                    new_sample = dist.sample()
                    if isinstance(new_sample, tuple):
                        new_sample = new_sample[0]
                    if new_sample.dim() > 1:
                        new_sample = new_sample.view(batch, -1)[:, 0].unsqueeze(1)
                    else:
                        new_sample = new_sample.unsqueeze(1)
                    new_sample = torch.clamp(new_sample, min=lower[i], max=upper[i])
                    sample = torch.where(mask, new_sample, sample)
                    mask = (torch.abs(sample - target) > max_dev)
                    tries += 1

            samples.append(sample)
            curr_input = torch.cat((curr_input, sample), dim=1)  # (batch, i+2)

        return samples, distributions

# End of file
