#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STL-10 图像分类 — 主程序入口
运行基础模型训练 + 评估 + Grad-CAM 可视化
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.cnn import get_model, count_parameters
from utils.data_loader import get_data_loaders
from utils.train import train_model
from utils.evaluate import evaluate_model
from visualization.plot import plot_training_curves, plot_confusion_matrix, plot_per_class_accuracy, plot_gradcam
from config import GENERATE_GRADCAM, NUM_GRADCAM_SAMPLES


def main():
    print("=" * 70)
    print("STL-10 图像分类 — CNN 基线训练")
    print("=" * 70)

    # Step 1: 加载数据
    print("\n[Step 1] 加载数据集...")
    train_loader, val_loader, test_loader = get_data_loaders(use_augmentation=True)

    # Step 2: 创建模型
    print("\n[Step 2] 创建模型 (BasicCNN)...")
    model = get_model('basic')
    print(f"  参数量: {count_parameters(model):,} ({count_parameters(model)/1e6:.2f}M)")

    # Step 3: 训练
    print("\n[Step 3] 开始训练...")
    history = train_model(model, train_loader, val_loader, model_name="basic_cnn")

    # Step 4: 训练曲线
    print("\n[Step 4] 生成训练曲线...")
    plot_training_curves(history, model_name="basic_cnn", save=True)

    # Step 5: 测试集评估
    print("\n[Step 5] 测试集评估...")
    results, cm = evaluate_model(model, test_loader, model_name="basic_cnn")
    plot_confusion_matrix(cm, model_name="basic_cnn", save=True)
    plot_per_class_accuracy(results, model_name="basic_cnn", save=True)

    # Step 6: Grad-CAM
    if GENERATE_GRADCAM:
        print("\n[Step 6] 生成 Grad-CAM 可视化...")
        plot_gradcam(model, test_loader, model_name="basic_cnn",
                     num_samples=NUM_GRADCAM_SAMPLES)

    print("\n" + "=" * 70)
    print("完成！结果保存在 results/ 目录")
    print("=" * 70)

    return model, history, results


if __name__ == "__main__":
    model, history, results = main()
