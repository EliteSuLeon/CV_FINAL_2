"""PointNet classification model, ported 1:1 from the official TensorFlow code.

Reference files (charlesq34/pointnet @ 2618f72):
  models/pointnet_cls.py, models/pointnet_cls_basic.py, models/transform_nets.py, utils/tf_util.py

Faithfulness notes (see PointNet_Reproduction_Spec.md, Sec. 4 and 6.1):
  * BatchNorm is re-implemented to match tf_util.batch_norm_template:
      - eps = 1e-3
      - biased batch variance (tf.nn.moments)
      - moving averages: shadow = decay * shadow + (1 - decay) * batch_stat,
        shadows initialised to 0 (TF ExponentialMovingAverage on a tensor)
      - 'decay' follows the bn_decay schedule (0.5 -> 0.99), set from train.py
  * Weights: Xavier/Glorot uniform with TF fan conventions
      (conv kernel [kh, kw, in, out] -> fan_in = kh*kw*in, fan_out = kh*kw*out),
    biases = 0.
  * The first layer of the network and of the input T-Net is a TF conv2d with
    kernel [1, 3] on a B x N x 3 x 1 "image". This equals a shared Linear 3 -> 64,
    but the TF Xavier fans are fan_in = 3, fan_out = 3 * 64 = 192.
  * T-Net output layer: weights = 0, bias = 0, identity added to the output.
  * Points are row vectors: x_transformed = x @ T.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def tf_xavier_uniform_(weight: torch.Tensor, fan_in: int, fan_out: int) -> None:
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    with torch.no_grad():
        weight.uniform_(-limit, limit)


class TFBatchNorm(nn.Module):
    """BatchNorm matching tf_util.batch_norm_template (works on B x C or B x C x N)."""

    def __init__(self, num_channels: int, eps: float = 1e-3):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_channels))
        self.beta = nn.Parameter(torch.zeros(num_channels))
        self.register_buffer("moving_mean", torch.zeros(num_channels))
        self.register_buffer("moving_var", torch.zeros(num_channels))
        self.decay = 0.9  # tf_util default when bn_decay is None; overwritten by train.py

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dims = (0,) if x.dim() == 2 else (0, 2)
        shape = (1, -1) if x.dim() == 2 else (1, -1, 1)
        if self.training:
            mean = x.mean(dim=dims)
            var = x.var(dim=dims, unbiased=False)
            with torch.no_grad():
                d = self.decay
                self.moving_mean.mul_(d).add_((1.0 - d) * mean.detach())
                self.moving_var.mul_(d).add_((1.0 - d) * var.detach())
        else:
            mean, var = self.moving_mean, self.moving_var
        x_hat = (x - mean.view(shape)) / torch.sqrt(var.view(shape) + self.eps)
        return x_hat * self.gamma.view(shape) + self.beta.view(shape)


class PointConv(nn.Module):
    """Shared per-point layer = tf_util.conv2d(kernel [1,1] or [1,3]) + BN + ReLU."""

    def __init__(self, c_in, c_out, tf_fan_in=None, tf_fan_out=None, bn=True, relu=True):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=1, bias=True)
        tf_xavier_uniform_(self.conv.weight, tf_fan_in or c_in, tf_fan_out or c_out)
        nn.init.zeros_(self.conv.bias)
        self.bn = TFBatchNorm(c_out) if bn else None
        self.relu = relu

    def forward(self, x):  # x: B x C x N
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        return F.relu(x) if self.relu else x


class FC(nn.Module):
    """tf_util.fully_connected + optional BN + optional ReLU."""

    def __init__(self, c_in, c_out, bn=True, relu=True):
        super().__init__()
        self.fc = nn.Linear(c_in, c_out, bias=True)
        tf_xavier_uniform_(self.fc.weight, c_in, c_out)
        nn.init.zeros_(self.fc.bias)
        self.bn = TFBatchNorm(c_out) if bn else None
        self.relu = relu

    def forward(self, x):
        x = self.fc(x)
        if self.bn is not None:
            x = self.bn(x)
        return F.relu(x) if self.relu else x


class TNet(nn.Module):
    """transform_nets.input_transform_net (K=3) / feature_transform_net (K=64)."""

    def __init__(self, K: int):
        super().__init__()
        self.K = K
        if K == 3:  # tconv1: kernel [1,3] on a 1-channel image
            self.conv1 = PointConv(3, 64, tf_fan_in=3, tf_fan_out=3 * 64)
        else:       # tconv1: kernel [1,1], in = K
            self.conv1 = PointConv(K, 64)
        self.conv2 = PointConv(64, 128)
        self.conv3 = PointConv(128, 1024)
        self.fc1 = FC(1024, 512)
        self.fc2 = FC(512, 256)
        # transform_XYZ / transform_feat: weights 0, biases 0, + identity
        self.weights = nn.Parameter(torch.zeros(256, K * K))
        self.biases = nn.Parameter(torch.zeros(K * K))
        self.register_buffer("identity", torch.eye(K).flatten())

    def forward(self, x):  # x: B x K x N
        B = x.shape[0]
        x = self.conv3(self.conv2(self.conv1(x)))
        x = torch.max(x, dim=2)[0]  # max-pool over points
        x = self.fc2(self.fc1(x))
        t = x @ self.weights + self.biases + self.identity
        return t.view(B, self.K, self.K)


def apply_transform(x, T):
    """x: B x C x N (column layout), T: B x C x C; TF: points(BxNxC) @ T."""
    return torch.bmm(x.transpose(1, 2), T).transpose(1, 2)


class PointNetCls(nn.Module):
    """models/pointnet_cls.py (full model, with input + feature transform)."""

    def __init__(self, num_classes: int = 40, keep_prob: float = 0.7):
        super().__init__()
        self.input_tnet = TNet(3)
        self.conv1 = PointConv(3, 64, tf_fan_in=3, tf_fan_out=3 * 64)  # kernel [1,3]
        self.conv2 = PointConv(64, 64)
        self.feature_tnet = TNet(64)
        self.conv3 = PointConv(64, 64)
        self.conv4 = PointConv(64, 128)
        self.conv5 = PointConv(128, 1024)
        self.fc1 = FC(1024, 512)
        self.dp1 = nn.Dropout(p=1.0 - keep_prob)
        self.fc2 = FC(512, 256)
        self.dp2 = nn.Dropout(p=1.0 - keep_prob)
        self.fc3 = FC(256, num_classes, bn=False, relu=False)

    def forward(self, points):  # points: B x N x 3 (same layout as TF placeholder)
        x = points.transpose(1, 2)              # B x 3 x N
        T1 = self.input_tnet(x)
        x = apply_transform(x, T1)
        x = self.conv2(self.conv1(x))           # B x 64 x N
        T2 = self.feature_tnet(x)
        x = apply_transform(x, T2)
        x = self.conv5(self.conv4(self.conv3(x)))
        x = torch.max(x, dim=2)[0]              # global feature B x 1024
        x = self.dp1(self.fc1(x))
        x = self.dp2(self.fc2(x))
        logits = self.fc3(x)
        return logits, {"transform": T2, "input_transform": T1}


class PointNetClsBasic(nn.Module):
    """models/pointnet_cls_basic.py (vanilla: no transforms, one dropout after fc2)."""

    def __init__(self, num_classes: int = 40, keep_prob: float = 0.7):
        super().__init__()
        self.conv1 = PointConv(3, 64, tf_fan_in=3, tf_fan_out=3 * 64)
        self.conv2 = PointConv(64, 64)
        self.conv3 = PointConv(64, 64)
        self.conv4 = PointConv(64, 128)
        self.conv5 = PointConv(128, 1024)
        self.fc1 = FC(1024, 512)
        self.fc2 = FC(512, 256)
        self.dp1 = nn.Dropout(p=1.0 - keep_prob)
        self.fc3 = FC(256, num_classes, bn=False, relu=False)

    def forward(self, points):
        x = points.transpose(1, 2)
        x = self.conv5(self.conv4(self.conv3(self.conv2(self.conv1(x)))))
        x = torch.max(x, dim=2)[0]
        x = self.dp1(self.fc2(self.fc1(x)))
        return self.fc3(x), {}


def get_loss(logits, labels, end_points, reg_weight: float = 0.001):
    """pointnet_cls.get_loss: mean CE + reg_weight * tf.nn.l2_loss(A A^T - I).

    tf.nn.l2_loss(x) = sum(x**2) / 2 over the WHOLE B x K x K tensor,
    i.e. summed (not averaged) over the batch.
    Returns (total, classify_loss, mat_diff_loss).
    """
    classify_loss = F.cross_entropy(logits, labels)
    if "transform" not in end_points:  # basic model has no regulariser
        zero = logits.new_zeros(())
        return classify_loss, classify_loss, zero
    A = end_points["transform"]
    K = A.shape[1]
    mat_diff = torch.bmm(A, A.transpose(1, 2)) - torch.eye(K, device=A.device, dtype=A.dtype)
    mat_diff_loss = 0.5 * torch.sum(mat_diff ** 2)
    return classify_loss + reg_weight * mat_diff_loss, classify_loss, mat_diff_loss


def set_bn_decay(model: nn.Module, decay: float) -> None:
    for m in model.modules():
        if isinstance(m, TFBatchNorm):
            m.decay = float(decay)


def build_model(name: str, num_classes: int = 40) -> nn.Module:
    if name == "pointnet_cls":
        return PointNetCls(num_classes)
    if name == "pointnet_cls_basic":
        return PointNetClsBasic(num_classes)
    raise ValueError(f"unknown model {name}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
