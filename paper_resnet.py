"""
paper_resnet.py
===============

构建ResNet-18分类网络。

与 ``torchvision`` 默认 ResNet 的差异
------------------------------------
1. **输入通道数**：ImageNet 预训练模型默认 ``conv1.in_channels == 3``（RGB）。
   本任务输入为 2 通道时频图（幅度 + 相位），因此需把首层 ``conv1`` 改为 ``in_channels=2``。
2. **输入分辨率**：论文为 ``1024×1024``，远大于 ImageNet 的 ``224×224``，但 ResNet 的结构
   （卷积 + BN + 下采样 + 全局平均池化 + 全连接）对 空间尺寸只要是 32 的倍数 即可工作，
   ``1024`` 满足该条件。

权重初始化
----------
``weights=None``：不使用 ImageNet 迁移权重，从随机初始化开始训练，与论文作为 **数据集验证基线**
的设定一致（论文未描述使用外部预训练权重）。
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes: int, in_channels: int = 2) -> nn.Module:
    """
    构建用于 DroneRFa 机型识别的 ResNet-18。

    参数
    ----
    num_classes:
        输出类别数，应等于 ``len(str2id)``（由当前数据集中出现过的 ``T...`` 机型种类数决定）。
    in_channels:
        输入特征通道数；论文为 **2**。

    返回
    ----
    nn.Module
        ``forward(x)`` 期望 ``x`` 形状 ``(N, in_channels, H, W)``，输出 logits ``(N, num_classes)``。
    """
    model = models.resnet18(weights=None)
    # 替换首层 7x7 卷积：保持 stride=2、padding=3，与原版 ResNet-18 一致，仅改变输入通道数。
    model.conv1 = nn.Conv2d(
        in_channels,
        64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False,
    )
    # 原版最后一层 fc 输出 1000 类；此处改为数据集中的机型类别数。
    model.fc = nn.Linear(512, num_classes)
    return model
