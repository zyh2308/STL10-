# -*- coding: utf-8 -*-
"""
模型评估
包含分类报告、混淆矩阵、指标计算
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import json
from config import DEVICE, CLASS_NAMES, NUM_CLASSES, RESULTS_DIR


def evaluate_model(model, test_loader, model_name="model"):
    """
    在测试集上评估模型
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        model_name: 模型名称
    Returns:
        report: 包含各项指标的字典
    """
    model.eval()
    model = model.to(DEVICE)
    
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)
    
    # 基础指标
    accuracy = accuracy_score(all_targets, all_preds) * 100
    
    # 详细分类报告
    report = classification_report(
        all_targets, all_preds, 
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )
    
    # 混淆矩阵
    cm = confusion_matrix(all_targets, all_preds)
    
    # Top-3准确率
    top3_acc = compute_topk_accuracy(all_probs, all_targets, k=3)
    
    # 打印结果
    print("=" * 70)
    print(f"模型评估报告: {model_name}")
    print("=" * 70)
    print(f"\n整体准确率: {accuracy:.2f}%")
    print(f"Top-3准确率: {top3_acc:.2f}%")
    print(f"\n详细分类报告:")
    print(classification_report(all_targets, all_preds, target_names=CLASS_NAMES, zero_division=0))
    
    # 保存结果
    results = {
        'model_name': model_name,
        'accuracy': accuracy,
        'top3_accuracy': top3_acc,
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
        'per_class_accuracy': compute_per_class_accuracy(cm)
    }
    
    # 保存到文件
    save_path = f"{RESULTS_DIR}/{model_name}_evaluation.json"
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n评估结果已保存到: {save_path}")
    
    return results, cm


def compute_topk_accuracy(probs, targets, k=3):
    """计算Top-k准确率"""
    topk_preds = np.argsort(probs, axis=1)[:, -k:]
    correct = 0
    for i, target in enumerate(targets):
        if target in topk_preds[i]:
            correct += 1
    return 100.0 * correct / len(targets)


def compute_per_class_accuracy(confusion_matrix):
    """计算每个类别的准确率"""
    per_class_acc = {}
    for i, class_name in enumerate(CLASS_NAMES):
        tp = confusion_matrix[i, i]
        total = confusion_matrix[i, :].sum()
        acc = 100.0 * tp / total if total > 0 else 0.0
        per_class_acc[class_name] = acc
    return per_class_acc


def get_model_predictions(model, test_loader):
    """获取模型预测结果（用于可视化）"""
    model.eval()
    model = model.to(DEVICE)
    
    all_images = []
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_images.extend(inputs.cpu())
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return {
        'images': all_images,
        'preds': np.array(all_preds),
        'targets': np.array(all_targets),
        'probs': np.array(all_probs)
    }


if __name__ == "__main__":
    # 测试评估
    from models.cnn import BasicCNN
    from utils.data_loader import get_data_loaders
    
    print("测试评估函数...")
    _, _, test_loader = get_data_loaders(use_augmentation=False)
    
    model = BasicCNN()
    results, cm = evaluate_model(model, test_loader, model_name="test")
    
    print(f"\n混淆矩阵形状: {cm.shape}")
    print(f"各类别准确率: {results['per_class_accuracy']}")
