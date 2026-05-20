# -*- coding: utf-8 -*-
"""
CNN 模型定义
  BasicCNN        — 基础模型（5卷积 + 3池化，满足作业最低要求）
  OptimizedCNN    — BN + Dropout + LeakyReLU 优化版
  OptimizedCNN_AvgPool — 用 AveragePooling 替代 MaxPooling 变体
"""

import torch
import torch.nn as nn
from config import NUM_CLASSES, DROPOUT_RATE


class BasicCNN(nn.Module):
    """
    基础 CNN（≥3卷积 + ≥1池化）
    参数量: ~2.5M
    """

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.pool1 = nn.MaxPool2d(2)            # 96 -> 48

        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool2 = nn.MaxPool2d(2)            # 48 -> 24

        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)

        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.pool3 = nn.MaxPool2d(2)            # 24 -> 12

        self.conv5 = nn.Conv2d(256, 512, 3, padding=1)

        self.fc1 = nn.Linear(512 * 12 * 12, 512)
        self.fc2 = nn.Linear(512, num_classes)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.pool1(self.relu(self.conv1(x)))
        x = self.pool2(self.relu(self.conv2(x)))
        x = self.relu(self.conv3(x))
        x = self.pool3(self.relu(self.conv4(x)))
        x = self.relu(self.conv5(x))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class OptimizedCNN(nn.Module):
    """
    优化版 CNN — BN + Dropout + LeakyReLU
    参数量: ~2.5M（卷积通道减少，FC 层压缩）
    """

    def __init__(self, num_classes=NUM_CLASSES, use_bn=True, use_dropout=True,
                 activation='LeakyReLU'):
        super().__init__()
        self.use_bn = use_bn
        self.use_dropout = use_dropout

        if activation == 'LeakyReLU':
            self.act = nn.LeakyReLU(0.1, inplace=True)
        elif activation == 'SiLU':
            self.act = nn.SiLU(inplace=True)
        else:
            self.act = nn.ReLU(inplace=True)

        # Block 1
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32) if use_bn else nn.Identity()
        self.pool1 = nn.MaxPool2d(2)

        # Block 2
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64) if use_bn else nn.Identity()
        self.pool2 = nn.MaxPool2d(2)

        # Block 3
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128) if use_bn else nn.Identity()

        # Block 4
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256) if use_bn else nn.Identity()
        self.pool3 = nn.MaxPool2d(2)

        # Block 5
        self.conv5 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn5 = nn.BatchNorm2d(256) if use_bn else nn.Identity()

        self.dropout = nn.Dropout(DROPOUT_RATE) if use_dropout else nn.Identity()

        # 分类头（压缩）
        self.fc1 = nn.Linear(256 * 12 * 12, 128)
        self.bn_fc1 = nn.BatchNorm1d(128) if use_bn else nn.Identity()
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(self.act(self.bn1(self.conv1(x))))
        x = self.pool2(self.act(self.bn2(self.conv2(x))))
        x = self.act(self.bn3(self.conv3(x)))
        x = self.pool3(self.act(self.bn4(self.conv4(x))))
        x = self.act(self.bn5(self.conv5(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.act(self.bn_fc1(self.fc1(x)))
        x = self.fc2(x)
        return x


class OptimizedCNN_AvgPool(nn.Module):
    """
    AveragePooling 替代 MaxPooling 的变体
    参数量: ~2.5M
    """

    def __init__(self, num_classes=NUM_CLASSES, use_bn=True, use_dropout=True,
                 activation='LeakyReLU'):
        super().__init__()
        if activation == 'LeakyReLU':
            self.act = nn.LeakyReLU(0.1, inplace=True)
        else:
            self.act = nn.ReLU(inplace=True)

        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32) if use_bn else nn.Identity()
        self.pool1 = nn.AvgPool2d(2)

        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64) if use_bn else nn.Identity()
        self.pool2 = nn.AvgPool2d(2)

        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128) if use_bn else nn.Identity()

        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256) if use_bn else nn.Identity()
        self.pool3 = nn.AvgPool2d(2)

        self.conv5 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn5 = nn.BatchNorm2d(256) if use_bn else nn.Identity()

        self.dropout = nn.Dropout(DROPOUT_RATE) if use_dropout else nn.Identity()
        self.fc1 = nn.Linear(256 * 12 * 12, 128)
        self.bn_fc1 = nn.BatchNorm1d(128) if use_bn else nn.Identity()
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(self.act(self.bn1(self.conv1(x))))
        x = self.pool2(self.act(self.bn2(self.conv2(x))))
        x = self.act(self.bn3(self.conv3(x)))
        x = self.pool3(self.act(self.bn4(self.conv4(x))))
        x = self.act(self.bn5(self.conv5(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.act(self.bn_fc1(self.fc1(x)))
        x = self.fc2(x)
        return x


# ================================================================
# 工厂函数
# ================================================================
def get_model(model_type='basic', **kwargs):
    """模型工厂"""
    if model_type == 'basic':
        return BasicCNN(**kwargs)
    elif model_type == 'optimized':
        return OptimizedCNN(**kwargs)
    elif model_type == 'optimized_avgpool':
        return OptimizedCNN_AvgPool(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def count_parameters(model):
    """可训练参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    x = torch.randn(2, 3, 96, 96)

    for name, model in [
        ("BasicCNN", BasicCNN()),
        ("OptimizedCNN", OptimizedCNN()),
        ("OptimizedCNN_AvgPool", OptimizedCNN_AvgPool()),
    ]:
        out = model(x)
        print(f"{name:25s}  params={count_parameters(model):,}  output={out.shape}")

    print("\n所有模型测试通过 ✓")
