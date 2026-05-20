#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3 组优化对比实验
  【实验1】数据增强：无增强 vs RandomCrop + HorizontalFlip + ColorJitter
  【实验2】模型结构：BasicCNN vs BN+Dropout(MaxPool) vs BN+Dropout(AvgPool)
  【实验3】训练策略：CE+Adam vs LabelSmoothing + AdamW + CosineAnnealingLR
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import config
from models.cnn import get_model, count_parameters
from utils.data_loader import get_data_loaders
from utils.train import train_model
from utils.evaluate import evaluate_model
from visualization.plot import (
    plot_training_curves, plot_confusion_matrix,
    plot_comparison, compare_model_results,
    plot_per_class_accuracy, plot_per_class_comparison,
)


# ================================================================
# 实验1：数据增强
# ================================================================
def experiment_1_data_augmentation():
    """对比：无增强 vs RandomCrop + HorizontalFlip + ColorJitter"""
    print("\n" + "=" * 70)
    print("实验1: 数据增强对比")
    print("=" * 70)

    # ---- 对照组：无增强 ----
    print("\n【对照组】无数据增强")
    train_loader, val_loader, test_loader = get_data_loaders(use_augmentation=False)
    model_base = get_model('basic')
    h1 = train_model(model_base, train_loader, val_loader, model_name="exp1_no_aug")
    r1, cm1 = evaluate_model(model_base, test_loader, model_name="exp1_no_aug")
    plot_training_curves(h1, model_name="exp1_no_aug", save=True)
    plot_confusion_matrix(cm1, model_name="exp1_no_aug", save=True)
    plot_per_class_accuracy(r1, model_name="exp1_no_aug")

    # ---- 优化组：数据增强 ----
    print("\n【优化组】RandomCrop + HorizontalFlip + ColorJitter")
    train_loader, val_loader, test_loader = get_data_loaders(use_augmentation=True)
    model_aug = get_model('basic')
    h2 = train_model(model_aug, train_loader, val_loader, model_name="exp1_with_aug")
    r2, cm2 = evaluate_model(model_aug, test_loader, model_name="exp1_with_aug")
    plot_training_curves(h2, model_name="exp1_with_aug", save=True)
    plot_confusion_matrix(cm2, model_name="exp1_with_aug", save=True)
    plot_per_class_accuracy(r2, model_name="exp1_with_aug")

    # ---- 对比 ----
    plot_comparison([h1, h2], ['No Augmentation', 'With Augmentation'],
                    metric='val_acc', title='Exp1: Data Augmentation (Val Acc)',
                    filename='exp1_comparison_val_acc')
    compare_model_results([r1, r2], ['No Augmentation', 'With Augmentation'],
                          filename='exp1_model_metrics')
    plot_per_class_comparison([r1, r2], ['No Augmentation', 'With Augmentation'],
                              filename='exp1_per_class_comparison')

    return [h1, h2], [r1, r2]


# ================================================================
# 实验2：模型结构 & 正则化（含 MaxPool vs AvgPool）
# ================================================================
def experiment_2_model_structure():
    """对比：BasicCNN vs BN+Dropout(MaxPool) vs BN+Dropout(AvgPool)"""
    print("\n" + "=" * 70)
    print("实验2: 模型结构 & 正则化对比")
    print("=" * 70)

    train_loader, val_loader, test_loader = get_data_loaders(use_augmentation=True)

    # ---- 对照组：BasicCNN ----
    print("\n【对照组】BasicCNN (5卷积+3池化, 无BN/Dropout, 全连接, MaxPool)")
    original_bn = config.USE_BATCHNORM
    original_do = config.USE_DROPOUT
    config.USE_BATCHNORM = False
    config.USE_DROPOUT = False
    model_basic = get_model('basic')
    print(f"  参数量: {count_parameters(model_basic):,}")
    h1 = train_model(model_basic, train_loader, val_loader, model_name="exp2_basic")
    r1, cm1 = evaluate_model(model_basic, test_loader, model_name="exp2_basic")
    plot_training_curves(h1, model_name="exp2_basic", save=True)
    plot_confusion_matrix(cm1, model_name="exp2_basic", save=True)
    plot_per_class_accuracy(r1, model_name="exp2_basic")

    # ---- 优化组A：BN + Dropout + MaxPool ----
    print("\n【优化组A】BatchNorm + Dropout + MaxPool")
    config.USE_BATCHNORM = True
    config.USE_DROPOUT = True
    model_maxpool = get_model('optimized')
    print(f"  参数量: {count_parameters(model_maxpool):,}")
    h2 = train_model(model_maxpool, train_loader, val_loader, model_name="exp2_maxpool")
    r2, cm2 = evaluate_model(model_maxpool, test_loader, model_name="exp2_maxpool")
    plot_training_curves(h2, model_name="exp2_maxpool", save=True)
    plot_confusion_matrix(cm2, model_name="exp2_maxpool", save=True)
    plot_per_class_accuracy(r2, model_name="exp2_maxpool")

    # ---- 优化组B：BN + Dropout + AvgPool ----
    print("\n【优化组B】BatchNorm + Dropout + AvgPool")
    model_avgpool = get_model('optimized_avgpool')
    print(f"  参数量: {count_parameters(model_avgpool):,}")
    h3 = train_model(model_avgpool, train_loader, val_loader, model_name="exp2_avgpool")
    r3, cm3 = evaluate_model(model_avgpool, test_loader, model_name="exp2_avgpool")
    plot_training_curves(h3, model_name="exp2_avgpool", save=True)
    plot_confusion_matrix(cm3, model_name="exp2_avgpool", save=True)
    plot_per_class_accuracy(r3, model_name="exp2_avgpool")

    config.USE_BATCHNORM = original_bn
    config.USE_DROPOUT = original_do

    # ---- 对比 ----
    labels = ['BasicCNN (no BN/Dropout)', 'BN+Dropout+MaxPool', 'BN+Dropout+AvgPool']
    plot_comparison([h1, h2, h3], labels, metric='val_acc',
                    title='Exp2: Model Structure Comparison (Val Acc)',
                    filename='exp2_comparison_val_acc')
    compare_model_results([r1, r2, r3], labels, filename='exp2_model_metrics')
    plot_per_class_comparison([r1, r2, r3], labels, filename='exp2_per_class_comparison')

    return [h1, h2, h3], [r1, r2, r3]


# ================================================================
# 实验3：训练策略
# ================================================================
def experiment_3_training_strategy():
    """对比：CE+Adam vs LabelSmoothing + AdamW + CosineAnnealingLR"""
    print("\n" + "=" * 70)
    print("实验3: 训练策略对比")
    print("=" * 70)

    train_loader, val_loader, test_loader = get_data_loaders(use_augmentation=True)

    # ---- 对照组：CE + Adam, 无调度 ----
    print("\n【对照组】CrossEntropy + Adam, 无学习率调度")
    original_opt = config.OPTIMIZER
    original_ls = config.USE_LABEL_SMOOTHING
    original_lrsched = config.USE_LR_SCHEDULER
    config.OPTIMIZER = "Adam"
    config.USE_LABEL_SMOOTHING = False
    config.USE_LR_SCHEDULER = False
    config.USE_BATCHNORM = True
    config.USE_DROPOUT = True
    model1 = get_model('optimized')
    h1 = train_model(model1, train_loader, val_loader, model_name="exp3_baseline")
    r1, cm1 = evaluate_model(model1, test_loader, model_name="exp3_baseline")
    plot_training_curves(h1, model_name="exp3_baseline", save=True)
    plot_confusion_matrix(cm1, model_name="exp3_baseline", save=True)
    plot_per_class_accuracy(r1, model_name="exp3_baseline")

    # ---- 优化组：LabelSmoothing + AdamW + CosineAnnealingLR ----
    print("\n【优化组】LabelSmoothing + AdamW + CosineAnnealingLR")
    config.OPTIMIZER = "AdamW"
    config.USE_LABEL_SMOOTHING = True
    config.USE_LR_SCHEDULER = True
    config.LR_SCHEDULER = "CosineAnnealingLR"
    model2 = get_model('optimized')
    h2 = train_model(model2, train_loader, val_loader, model_name="exp3_optimized")
    r2, cm2 = evaluate_model(model2, test_loader, model_name="exp3_optimized")
    plot_training_curves(h2, model_name="exp3_optimized", save=True)
    plot_confusion_matrix(cm2, model_name="exp3_optimized", save=True)
    plot_per_class_accuracy(r2, model_name="exp3_optimized")

    config.OPTIMIZER = original_opt
    config.USE_LABEL_SMOOTHING = original_ls
    config.USE_LR_SCHEDULER = original_lrsched

    # ---- 对比 ----
    plot_comparison([h1, h2], ['CE + Adam', 'LabelSmoothing + AdamW + CosineLR'],
                    metric='val_acc', title='Exp3: Training Strategy Comparison',
                    filename='exp3_comparison_val_acc')
    compare_model_results([r1, r2], ['CE + Adam', 'LabelSmoothing + AdamW + CosineLR'],
                          filename='exp3_model_metrics')
    plot_per_class_comparison([r1, r2], ['CE + Adam', 'LabelSmoothing + AdamW + CosineLR'],
                              filename='exp3_per_class_comparison')

    return [h1, h2], [r1, r2]


# ================================================================
# 综合对比
# ================================================================
def run_final_summary(exp1_data, exp2_data, exp3_data):
    """汇总 3 组实验中各组最优结果"""
    print("\n" + "=" * 70)
    print("综合对比：3 组优化方案最终性能")
    print("=" * 70)

    labels = [
        'Baseline (no aug, BasicCNN, CE+Adam)',
        'Exp1 Best: Data Augmentation',
        'Exp2 Best: BN+Dropout+MaxPool',
        'Exp3 Best: LS+AdamW+CosineLR',
    ]

    results_list = [
        exp1_data[0][0],   # 对照组
        exp1_data[0][1],   # 增强
        exp2_data[0][1],   # MaxPool 优化组
        exp3_data[0][1],   # 训练策略优化组
    ]

    compare_model_results(results_list, labels, filename='final_model_metrics')
    plot_per_class_comparison(results_list, labels, filename='final_per_class_comparison')


# ================================================================
# 入口
# ================================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='STL-10 3组优化对比实验')
    parser.add_argument('--exp', type=int, default=0, choices=[0, 1, 2, 3],
                        help='运行指定实验 (0:全部, 1:数据增强, 2:模型结构, 3:训练策略)')
    args = parser.parse_args()

    exp_map = {
        1: experiment_1_data_augmentation,
        2: experiment_2_model_structure,
        3: experiment_3_training_strategy,
    }

    if args.exp in exp_map:
        exp_map[args.exp]()
    else:
        print("\n" + "=" * 70)
        print("STL-10 图像分类 — 3 组优化对比实验")
        print("=" * 70)
        print("预计总时间: ~2-3 小时 (RTX 2050，实验2含3变体)")
        print()

        e1_h, e1_r = experiment_1_data_augmentation()
        e2_h, e2_r = experiment_2_model_structure()
        e3_h, e3_r = experiment_3_training_strategy()

        run_final_summary(
            (e1_h, e1_r),
            (e2_h, e2_r),
            (e3_h, e3_r),
        )

        print("\n" + "=" * 70)
        print("3 组对比实验全部完成！结果保存在 results/ 目录")
        print("=" * 70)
