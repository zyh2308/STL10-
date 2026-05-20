#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STL-10 图像分类项目 — 全局配置
针对 RTX 2050 (4GB) + i5-12500H 优化
3 组优化实验：数据增强 / 模型结构 / 训练策略
"""

import os
import torch

# ================================================================
# 路径 & 设备
# ================================================================
DATA_DIR = "/home/basic_AI/project2/人工智能原理课程项目2/STL10"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# ================================================================
# 数据
# ================================================================
IMAGE_SIZE = 96
NUM_CLASSES = 10
CLASS_NAMES = ['airplane', 'bird', 'car', 'cat', 'deer',
               'dog', 'horse', 'monkey', 'ship', 'truck']
TRAIN_VAL_SPLIT = 0.8

# ================================================================
# 训练
# ================================================================
BATCH_SIZE = 32
NUM_EPOCHS = 80
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
OPTIMIZER = "Adam"              # 默认优化器（实验3切换为 AdamW）

# ================================================================
# 学习率调度（实验3用）
# ================================================================
USE_LR_SCHEDULER = False
LR_SCHEDULER = "CosineAnnealingLR"   # StepLR / CosineAnnealingLR / OneCycleLR
STEP_SIZE = 20
GAMMA = 0.5
ONECYCLE_MAX_LR = 0.002
ONECYCLE_PCT_START = 0.2

# ================================================================
# 模型（实验2用）
# ================================================================
USE_BATCHNORM = False
USE_DROPOUT = False
DROPOUT_RATE = 0.5
GAP_FEATURE_DIM = 128

# ================================================================
# 数据增强（实验1用）
# ================================================================
RANDOM_CROP_PAD = 4
RANDOM_HORIZONTAL_FLIP = 0.5
COLOR_JITTER_BRIGHTNESS = 0.2
COLOR_JITTER_CONTRAST = 0.2
COLOR_JITTER_SATURATION = 0.2
COLOR_JITTER_HUE = 0.1

# ================================================================
# Label Smoothing（实验3用）
# ================================================================
USE_LABEL_SMOOTHING = False
LABEL_SMOOTHING = 0.1

# ================================================================
# 早停
# ================================================================
USE_EARLY_STOPPING = True
PATIENCE = 15
MIN_DELTA = 0.001

# ================================================================
# 保存 & 可视化
# ================================================================
SAVE_BEST_MODEL = True
PRINT_INTERVAL = 50
SAVE_CURVES = True
GENERATE_CONFUSION_MATRIX = True
GENERATE_GRADCAM = True
NUM_GRADCAM_SAMPLES = 20
