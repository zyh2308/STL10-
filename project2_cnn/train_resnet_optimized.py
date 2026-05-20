#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ResNet18 从头训练 — 强增强 + Mixup + OneCycleLR + LabelSmoothing
所有优化均在训练策略层面，不加载任何预训练权重
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from config import DATA_DIR, CLASS_NAMES, NUM_CLASSES, RESULTS_DIR, DEVICE
from visualization.plot import (
    plot_training_curves, plot_confusion_matrix,
    plot_per_class_accuracy, plot_gradcam
)

BATCH_SIZE = 64
NUM_EPOCHS = 150
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
LABEL_SMOOTHING = 0.1
MIXUP_ALPHA = 0.2


def mixup_data(x, y, alpha=MIXUP_ALPHA):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    index = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[index], y, y[index], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def get_resnet18_from_scratch():
    """从头初始化 ResNet18，不加载任何预训练权重"""
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, NUM_CLASSES))
    return model


def train_one_epoch(model, loader, criterion, optimizer, scheduler, use_mixup=True):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        if use_mixup:
            inputs, y_a, y_b, lam = mixup_data(inputs, targets)
            outputs = model(inputs)
            loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
        else:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()
        total_loss += loss.item() * inputs.size(0)
        _, pred = outputs.max(1)
        if use_mixup:
            correct += (lam * pred.eq(y_a).float() + (1 - lam) * pred.eq(y_b).float()).sum().item()
        else:
            correct += pred.eq(targets).sum().item()
        total += targets.size(0)
    return total_loss / total, 100.0 * correct / total


def validate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * inputs.size(0)
            _, pred = outputs.max(1)
            correct += pred.eq(targets).sum().item()
            total += targets.size(0)
    return total_loss / total, 100.0 * correct / total


def main():
    print("=" * 70)
    print("ResNet18 从头训练 — Mixup + OneCycleLR + LabelSmoothing")
    print("=" * 70)

    # ---- 数据 ----
    train_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    class STL10(Dataset):
        def __init__(self, root, transform=None):
            self.transform = transform
            self.samples = []
            for c in CLASS_NAMES:
                d = os.path.join(root, c)
                if os.path.isdir(d):
                    for f in os.listdir(d):
                        if f.endswith(('.png', '.jpg', '.jpeg')):
                            self.samples.append((os.path.join(d, f), CLASS_NAMES.index(c)))
        def __len__(self): return len(self.samples)
        def __getitem__(self, i):
            img, lbl = self.samples[i]
            return self.transform(Image.open(img).convert('RGB')), lbl

    full_train = STL10(os.path.join(DATA_DIR, "train"), train_tf)
    test_set = STL10(os.path.join(DATA_DIR, "test"), test_tf)
    tv = int(0.8 * len(full_train))
    train_set, val_set = random_split(full_train, [tv, len(full_train) - tv],
                                       generator=torch.Generator().manual_seed(42))
    kw = dict(batch_size=BATCH_SIZE, num_workers=4, pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **kw)
    val_loader = DataLoader(val_set, shuffle=False, **kw)
    test_loader = DataLoader(test_set, shuffle=False, **kw)

    # ---- 模型（从头初始化）----
    print("\n[模型] 从头初始化 ResNet18...")
    model = get_resnet18_from_scratch().to(DEVICE)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {total_p/1e6:.1f}M  (从零训练)")

    # ---- 优化器 & 调度器 ----
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LEARNING_RATE,
        steps_per_epoch=len(train_loader), epochs=NUM_EPOCHS,
        pct_start=0.1, div_factor=25.0, final_div_factor=1e4
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    # ---- 训练 ----
    print(f"\n[训练] {NUM_EPOCHS} epochs, batch={BATCH_SIZE}, lr={LEARNING_RATE}")
    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    for epoch in range(1, NUM_EPOCHS + 1):
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer, scheduler)
        vl, va = validate(model, val_loader, criterion)
        history['train_loss'].append(tl); history['train_acc'].append(ta)
        history['val_loss'].append(vl);   history['val_acc'].append(va)
        if va > best_val_acc:
            best_val_acc = va
            torch.save(model.state_dict(), f"{RESULTS_DIR}/resnet18_opt_best.pth")
        if epoch % 15 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | Train Loss {tl:.4f} Acc {ta:.2f}% | Val Loss {vl:.4f} Acc {va:.2f}%")
    print(f"\n最佳验证准确率: {best_val_acc:.2f}%")

    # ---- 评估 ----
    model.load_state_dict(torch.load(f"{RESULTS_DIR}/resnet18_opt_best.pth"))
    plot_training_curves(history, model_name="resnet18_opt", save=True)

    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(DEVICE)
            _, pred = model(inputs).max(1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(targets.numpy())
    all_preds = np.array(all_preds); all_targets = np.array(all_targets)
    acc = accuracy_score(all_targets, all_preds) * 100
    cm = confusion_matrix(all_targets, all_preds)
    report = classification_report(all_targets, all_preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    print(f"\n测试准确率: {acc:.2f}%")
    print(classification_report(all_targets, all_preds, target_names=CLASS_NAMES, zero_division=0))

    plot_confusion_matrix(cm, model_name="resnet18_opt", save=True)
    results = {'model_name': 'resnet18_opt', 'accuracy': acc,
               'classification_report': report, 'confusion_matrix': cm.tolist(),
               'per_class_accuracy': {CLASS_NAMES[i]: float(100 * cm[i, i] / cm[i].sum()) for i in range(NUM_CLASSES)}}
    plot_per_class_accuracy(results, model_name="resnet18_opt", save=True)
    with open(f"{RESULTS_DIR}/resnet18_opt_evaluation.json", 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n[可视化] 生成 Grad-CAM...")
    plot_gradcam(model, test_loader, model_name="resnet18_opt", num_samples=20)

    print("\n" + "=" * 70)
    print(f"完成！测试准确率: {acc:.2f}%")
    print("=" * 70)
    return model, history, results


if __name__ == "__main__":
    main()
