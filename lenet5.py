"""1998 年 LeNet-5 数字分类器，对应原论文图 2、图 3 与表 I。"""

import math
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


# 论文表 I 按输出特征图列出输入通道，从 0 开始编号。
C3_INPUTS = (
    (0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5), (0, 4, 5), (0, 1, 5),
    (0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5), (0, 3, 4, 5),
    (0, 1, 4, 5), (0, 1, 2, 5), (0, 1, 3, 4), (1, 2, 4, 5),
    (0, 2, 3, 5), (0, 1, 2, 3, 4, 5),
)

# 作者版 PDF 第 8 页图 3 的数字行。每个字符串从上至下记录 12 行，
# 每行从左至右记录 7 个像素，1 为印刷图上的黑色笔画。
DIGIT_BITMAPS = (
    "0111110 0000000 0011100 0110110 1100011 1100011 1100011 1100011 0110110 0011100 0000000 0000000",
    "0001100 0011100 0111100 0001100 0001100 0001100 0001100 0001100 0001100 0111111 0000000 0000000",
    "0111110 0000000 0111110 1100011 1000011 0000110 0011100 0110000 1100000 1111111 0000000 0000000",
    "1111111 0000011 0000110 0001100 0011110 0000011 0000011 0000011 1100011 0111110 0000000 0000000",
    "0111110 0000000 0000000 0110011 0110011 1110011 1100011 1100011 1100111 0111111 0000011 0000011",
    "0111110 0000000 1111111 1100000 1100000 0111100 0011110 0000011 1100011 0111110 0000000 0000000",
    "0011110 0110000 1100000 1100000 1111110 1110011 1100011 1100011 1110011 0111110 0000000 0000000",
    "1111111 0000011 0000011 0000110 0001100 0001100 0011000 0011000 0011000 0011000 0000000 0000000",
    "0111110 1100011 1100011 1100011 0111110 1100011 1100011 1100011 1100011 0111110 0000000 0000000",
    "0111110 1100111 1100011 1100011 1100111 0111111 0000011 0000011 0000110 0111100 0000000 0000000",
)


def preprocess(pixels):
    """将一批 28×28 原始字节图居中补边，再映射到论文的输入强度。"""
    padded = F.pad(pixels.unsqueeze(1), (2, 2, 2, 2), value=0)
    return padded.float().mul_(1.275 / 255).sub_(0.1)


class ScaledTanh(nn.Module):
    def forward(self, x):
        return 1.7159 * torch.tanh((2.0 / 3.0) * x)


class Subsampling(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gain = nn.Parameter(torch.full((1, channels, 1, 1), 0.25))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        # 除数取 1 得到四个像素的和；初始系数 1/4 等价于从均值开始学习。
        pooled_sum = F.avg_pool2d(x, kernel_size=2, stride=2, divisor_override=1)
        return pooled_sum * self.gain + self.bias


class SparseC3(nn.Module):
    def __init__(self):
        super().__init__()
        positions = [out * 6 + inp for out, inputs in enumerate(C3_INPUTS) for inp in inputs]
        self.register_buffer("positions", torch.tensor(positions, dtype=torch.long))
        self.weight = nn.Parameter(torch.empty(len(positions), 5, 5))
        self.bias = nn.Parameter(torch.zeros(16))
        offset = 0
        for inputs in C3_INPUTS:
            fan_in = 25 * len(inputs)
            bound = math.sqrt(3.0 / fan_in)
            nn.init.uniform_(self.weight[offset:offset + len(inputs)], -bound, bound)
            offset += len(inputs)

    def forward(self, x):
        # 只有表 I 中 60 对通道拥有参数。前向时补零后调用 GPU 的卷积算子。
        dense = self.weight.new_zeros(16 * 6, 5, 5).index_copy(0, self.positions, self.weight)
        return F.conv2d(x, dense.reshape(16, 6, 5, 5), self.bias)


class RBFOutput(nn.Module):
    def __init__(self):
        super().__init__()
        rows = [[1.0 if bit == "1" else -1.0 for bit in digit.replace(" ", "")]
                for digit in DIGIT_BITMAPS]
        self.register_buffer("templates", torch.tensor(rows))

    def forward(self, features):
        return (features.unsqueeze(1) - self.templates.unsqueeze(0)).square().sum(dim=2)


class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(OrderedDict([
            ("C1", nn.Sequential(nn.Conv2d(1, 6, 5), ScaledTanh())),
            ("S2", nn.Sequential(Subsampling(6), ScaledTanh())),
            ("C3", nn.Sequential(SparseC3(), ScaledTanh())),
            ("S4", nn.Sequential(Subsampling(16), ScaledTanh())),
            ("C5", nn.Sequential(nn.Conv2d(16, 120, 5), ScaledTanh())),
            ("F6", nn.Sequential(nn.Flatten(), nn.Linear(120, 84), ScaledTanh())),
            ("RBF", RBFOutput()),
        ]))
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.layers(x)


def discriminative_loss(distances, target, background_energy):
    """用 logsumexp 实现原文第 II.C 节含背景项的判别损失。"""
    target_distance = distances.gather(1, target[:, None])
    background = distances.new_full((len(target), 1), background_energy)
    alternatives = torch.cat([distances, background], dim=1)
    # 将真类距离移入对数，可避免两个大数相减。预测使用最小距离。
    return torch.logsumexp(target_distance - alternatives, dim=1).mean()
