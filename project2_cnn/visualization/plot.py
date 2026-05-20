# -*- coding: utf-8 -*-
"""
可视化工具
包含 Loss/Accuracy 曲线、混淆矩阵、对比图、Grad-CAM
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
from config import CLASS_NAMES, RESULTS_DIR
import os
import torch
import torch.nn.functional as F

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False



def plot_training_curves(history, model_name="model", save=True):
    """
    绘制训练曲线（Loss + Accuracy）
    Args:
        history: 训练历史记录字典
        model_name: 模型名称
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss曲线
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Loss Curve', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy曲线
    axes[1].plot(epochs, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], 'r-', label='Val Acc', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Accuracy Curve', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # 过拟合分析（验证集准确率 - 训练集准确率）
    overfit = np.array(history['train_acc']) - np.array(history['val_acc'])
    axes[2].plot(epochs, overfit, 'g-', linewidth=2)
    axes[2].axhline(y=5, color='r', linestyle='--', label='Overfit Threshold (5%)')
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('Train Acc - Val Acc (%)', fontsize=12)
    axes[2].set_title('Overfitting Analysis', fontsize=14, fontweight='bold')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save:
        save_path = f"{RESULTS_DIR}/{model_name}_curves.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"训练曲线已保存: {save_path}")
    
    plt.show()


def plot_confusion_matrix(confusion_matrix, model_name="model", save=True, normalize=False):
    """
    绘制混淆矩阵热力图
    Args:
        confusion_matrix: numpy array (10x10)
        model_name: 模型名称
        normalize: 是否归一化
    """
    if normalize:
        confusion_matrix = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
        title_suffix = " (Normalized)"
    else:
        fmt = 'd'
        title_suffix = ""
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(confusion_matrix, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar_kws={'label': 'Count' if not normalize else 'Proportion'})
    plt.title(f'Confusion Matrix{title_suffix}\n{model_name}', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    
    if save:
        suffix = "_norm" if normalize else ""
        save_path = f"{RESULTS_DIR}/{model_name}_confusion_matrix{suffix}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"混淆矩阵已保存: {save_path}")
    
    plt.show()


def plot_comparison(histories, labels, metric='val_acc', title='Model Comparison', save=True, filename=None):
    """
    对比多个模型的训练曲线
    Args:
        histories: 多个模型的训练历史列表
        labels: 模型名称列表
        metric: 比较的指标 ('val_acc', 'val_loss', 'train_acc', 'train_loss')
        filename: 自定义保存文件名（不含扩展名），为 None 时自动命名
    """
    plt.figure(figsize=(10, 6))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for i, (history, label) in enumerate(zip(histories, labels)):
        epochs = range(1, len(history[metric]) + 1)
        plt.plot(epochs, history[metric], color=colors[i % len(colors)], 
                label=label, linewidth=2)
    
    ylabel = 'Accuracy (%)' if 'acc' in metric else 'Loss'
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save:
        fname = filename if filename else f"comparison_{metric}"
        save_path = f"{RESULTS_DIR}/{fname}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"对比图已保存: {save_path}")
    
    plt.show()


def plot_lr_history(history, model_name="model", save=True):
    """绘制学习率变化曲线"""
    plt.figure(figsize=(10, 5))
    epochs = range(1, len(history['lr']) + 1)
    plt.plot(epochs, history['lr'], 'purple', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Learning Rate', fontsize=12)
    plt.title(f'Learning Rate Schedule\n{model_name}', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    if save:
        save_path = f"{RESULTS_DIR}/{model_name}_lr_schedule.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"学习率曲线已保存: {save_path}")
    
    plt.show()


def compare_model_results(results_list, model_names, save=True, filename=None):
    """
    对比多个模型的最终评估结果
    Args:
        results_list: 评估结果列表
        model_names: 模型名称列表
        save: 是否保存
        filename: 自定义保存文件名（不含扩展名），为 None 时自动命名
    """
    metrics = ['accuracy', 'precision', 'recall', 'f1-score']
    
    # 提取每类的macro平均指标
    data = {metric: [] for metric in metrics}
    data['model'] = model_names
    
    for result in results_list:
        report = result['classification_report']['macro avg']
        data['accuracy'].append(result['accuracy'])
        data['precision'].append(report['precision'] * 100)
        data['recall'].append(report['recall'] * 100)
        data['f1-score'].append(report['f1-score'] * 100)
    
    # 绘制对比柱状图
    x = np.arange(len(model_names))
    width = 0.2
    
    plt.figure(figsize=(12, 6))
    for i, metric in enumerate(metrics):
        plt.bar(x + i*width, data[metric], width, label=metric.capitalize())
    
    plt.ylabel('Value (%)', fontsize=12)
    plt.title('Model Comparison: Evaluation Metrics', fontsize=14, fontweight='bold')
    plt.xticks(x + width * 1.5, model_names)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    if save:
        fname = filename if filename else "model_comparison_metrics"
        save_path = f"{RESULTS_DIR}/{fname}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"对比图已保存: {save_path}")
    
    plt.show()



def plot_per_class_accuracy(results, model_name="model", save=True, filename=None):
    """
    绘制单个模型的逐类准确率柱状图
    """
    per_class = results['per_class_accuracy']
    class_names = list(per_class.keys())
    accs = list(per_class.values())

    colors = plt.cm.Blues([min(1.0, (a - min(accs)) / (max(accs) - min(accs) + 1e-8) * 0.55 + 0.35) for a in accs])

    plt.figure(figsize=(12, 5))
    bars = plt.bar(class_names, accs, color=colors, edgecolor='navy', linewidth=1)
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                 f'{acc:.1f}%', ha='center', va='bottom', fontsize=9)
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title(f'Per-Class Accuracy\n{model_name}', fontsize=14, fontweight='bold')
    plt.ylim(0, max(accs) * 1.18)
    plt.xticks(rotation=30, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    if save:
        fname = filename if filename else f"{model_name}_per_class_acc"
        plt.savefig(f"{RESULTS_DIR}/{fname}.png", dpi=300, bbox_inches='tight')
        print(f"逐类准确率已保存: {fname}.png")

    plt.show()


def plot_per_class_comparison(results_list, labels, save=True, filename=None):
    """
    对比多个模型的逐类准确率
    """
    class_names = list(results_list[0]['per_class_accuracy'].keys())
    n_models = len(results_list)
    n_classes = len(class_names)

    x = np.arange(n_classes)
    width = 0.8 / n_models

    plt.figure(figsize=(14, 6))
    palette = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

    for i, (res, label) in enumerate(zip(results_list, labels)):
        accs = [res['per_class_accuracy'][c] for c in class_names]
        plt.bar(x + i * width, accs, width, label=label,
                color=palette[i % len(palette)], edgecolor='white', linewidth=0.5)

    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Per-Class Accuracy Comparison', fontsize=14, fontweight='bold')
    plt.xticks(x + width * (n_models - 1) / 2, class_names, rotation=30, ha='right')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    if save:
        fname = filename if filename else "per_class_comparison"
        plt.savefig(f"{RESULTS_DIR}/{fname}.png", dpi=300, bbox_inches='tight')
        print(f"逐类准确率对比已保存: {fname}.png")

    plt.show()


# ==================== Grad-CAM 可视化 ====================



class GradCAM:
    """
    Grad-CAM 类
    通过反向传播获取最后一层卷积的梯度热力图
    """
    def __init__(self, model, target_layer):
        """
        Args:
            model: 神经网络模型
            target_layer: 目标卷积层（如 model.features[-2]）
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()
    
    def _register_hooks(self):
        """注册前向和反向钩子"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)
    
    def generate(self, input_image, target_class=None):
        """
        生成Grad-CAM热力图
        Args:
            input_image: 输入图像 [1, C, H, W]
            target_class: 目标类别（None即预测类别）
        Returns:
            heatmap: 热力图 [H, W]
        """
        # 前向传播
        output = self.model(input_image)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # 反向传播
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0][target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # 计算权重
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        
        # 加权求和
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = F.relu(cam)  # 只保留正激活
        
        # 归一化到 [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam


def find_last_conv_layer(model):
    """
    自动查找模型最后一层卷积层
    """
    last_conv = None
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            last_conv = module
    if last_conv is None:
        raise ValueError("模型中未找到卷积层")
    return last_conv


def plot_gradcam(model, test_loader, model_name="model", num_samples=8, save=True):
    """
    生成Grad-CAM可视化图
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        model_name: 模型名称
        num_samples: 可视化样本数
    """
    from config import DEVICE, CLASS_NAMES
    
    model.eval()
    model = model.to(DEVICE)
    
    # 自动查找最后一层卷积
    try:
        target_layer = find_last_conv_layer(model)
        print(f"Grad-CAM目标层: {target_layer.__class__.__name__}")
    except ValueError as e:
        print(f"Grad-CAM不可用: {e}")
        return
    
    gradcam = GradCAM(model, target_layer)
    
    # 收集样本
    samples = []
    with torch.no_grad():
        for inputs, targets in test_loader:
            for i in range(len(inputs)):
                if len(samples) >= num_samples:
                    break
                samples.append((inputs[i], targets[i]))
            if len(samples) >= num_samples:
                break
    
    # 绘制
    fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))
    if num_samples == 1:
        axes = axes.reshape(2, 1)
    
    for i, (input_img, target) in enumerate(samples):
        # 准备输入
        input_tensor = input_img.unsqueeze(0).to(DEVICE)  # [1, C, H, W]
        
        # 获取预测
        with torch.no_grad():
            output = model(input_tensor)
            pred = output.argmax(dim=1).item()
        
        # 生成Grad-CAM
        heatmap = gradcam.generate(input_tensor, target_class=pred)
        
        # 反归一化图像用于显示
        mean = torch.tensor([0.4467, 0.4398, 0.4066]).view(3, 1, 1)
        std = torch.tensor([0.2603, 0.2566, 0.2713]).view(3, 1, 1)
        img_display = input_img.cpu() * std + mean
        img_display = img_display.clamp(0, 1).numpy().transpose(1, 2, 0)
        
        # 上采样热力图到图像大小
        heatmap_resized = np.zeros((img_display.shape[0], img_display.shape[1]))
        h, w = heatmap.shape
        for y in range(img_display.shape[0]):
            for x in range(img_display.shape[1]):
                sy = int(y * h / img_display.shape[0])
                sx = int(x * w / img_display.shape[1])
                heatmap_resized[y, x] = heatmap[sy, sx]
        
        # 原图
        axes[0, i].imshow(img_display)
        axes[0, i].set_title(f'True: {CLASS_NAMES[target]}\nPred: {CLASS_NAMES[pred]}',
                            fontsize=10, color='green' if pred == target else 'red')
        axes[0, i].axis('off')
        
        # 热力图叠加
        axes[1, i].imshow(img_display)
        axes[1, i].imshow(heatmap_resized, cmap='jet', alpha=0.5)
        axes[1, i].set_title(f'Grad-CAM (class: {CLASS_NAMES[pred]})', fontsize=10)
        axes[1, i].axis('off')
    
    plt.suptitle(f'Grad-CAM Visualization\n{model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save:
        save_path = f"{RESULTS_DIR}/{model_name}_gradcam.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Grad-CAM已保存: {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # 测试可视化
    print("测试可视化函数...")
    
    # 模拟训练历史
    fake_history = {
        'train_loss': [2.3, 1.8, 1.5, 1.2, 1.0, 0.8, 0.7, 0.6],
        'val_loss': [2.4, 1.9, 1.6, 1.4, 1.3, 1.2, 1.25, 1.3],  # 过拟合
        'train_acc': [20, 45, 60, 70, 78, 85, 88, 90],
        'val_acc': [18, 42, 58, 68, 75, 78, 77, 76],  # 验证集不再上升
        'lr': [0.001] * 8
    }
    
    plot_training_curves(fake_history, model_name="test", save=True)
    
    # 模拟混淆矩阵
    fake_cm = np.random.randint(0, 100, (10, 10))
    np.fill_diagonal(fake_cm, 800)  # 对角线大一些
    plot_confusion_matrix(fake_cm, model_name="test", save=True)
