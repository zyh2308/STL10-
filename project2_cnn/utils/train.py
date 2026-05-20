# -*- coding: utf-8 -*-
"""
训练流程
包含：训练循环、验证、早停、学习率调度、Label Smoothing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import time
from tqdm import tqdm
from config import (
    DEVICE, LEARNING_RATE, WEIGHT_DECAY, NUM_EPOCHS,
    OPTIMIZER, USE_LR_SCHEDULER, LR_SCHEDULER, STEP_SIZE, GAMMA,
    ONECYCLE_MAX_LR, ONECYCLE_PCT_START,
    USE_EARLY_STOPPING, PATIENCE, MIN_DELTA,
    PRINT_INTERVAL, SAVE_BEST_MODEL, RESULTS_DIR,
    USE_LABEL_SMOOTHING, LABEL_SMOOTHING, BATCH_SIZE,
)


# ================================================================
# Label Smoothing 损失函数
# ================================================================
class LabelSmoothingCrossEntropy(nn.Module):
    """标签平滑交叉熵损失"""

    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, pred, target):
        log_probs = F.log_softmax(pred, dim=-1)
        num_classes = pred.size(-1)
        with torch.no_grad():
            smooth_target = torch.zeros_like(log_probs)
            smooth_target.fill_(self.smoothing / (num_classes - 1))
            smooth_target.scatter_(1, target.unsqueeze(1), self.confidence)
        return (-smooth_target * log_probs).sum(dim=-1).mean()


# ================================================================
# 优化器 & 调度器
# ================================================================
def get_optimizer(model):
    if OPTIMIZER == "SGD":
        return optim.SGD(model.parameters(), lr=LEARNING_RATE,
                         momentum=0.9, weight_decay=WEIGHT_DECAY)
    elif OPTIMIZER == "Adam":
        return optim.Adam(model.parameters(), lr=LEARNING_RATE,
                          weight_decay=WEIGHT_DECAY)
    elif OPTIMIZER == "AdamW":
        return optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                           weight_decay=WEIGHT_DECAY)
    else:
        raise ValueError(f"Unknown optimizer: {OPTIMIZER}")


def get_scheduler(optimizer, steps_per_epoch=None):
    if not USE_LR_SCHEDULER:
        return None

    if LR_SCHEDULER == "StepLR":
        return optim.lr_scheduler.StepLR(optimizer, step_size=STEP_SIZE, gamma=GAMMA)
    elif LR_SCHEDULER == "CosineAnnealingLR":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    elif LR_SCHEDULER == "ReduceLROnPlateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5)
    elif LR_SCHEDULER == "OneCycleLR":
        if steps_per_epoch is None:
            raise ValueError("OneCycleLR requires steps_per_epoch")
        total_steps = NUM_EPOCHS * steps_per_epoch
        return optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=ONECYCLE_MAX_LR,
            total_steps=total_steps, pct_start=ONECYCLE_PCT_START,
            anneal_strategy='cos')
    return None


# ================================================================
# 早停
# ================================================================
class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_model_state = None

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0


# ================================================================
# 训练一个 epoch
# ================================================================
def train_epoch(model, train_loader, criterion, optimizer, epoch, scheduler):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch:3d}", ncols=100)
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        # OneCycleLR 按 step 更新
        if scheduler is not None and isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
            scheduler.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        if batch_idx % PRINT_INTERVAL == 0:
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*correct/total:.1f}%'
            })

    return running_loss / len(train_loader), 100. * correct / total


# ================================================================
# 验证
# ================================================================
def validate(model, val_loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    return running_loss / len(val_loader), 100. * correct / total


# ================================================================
# 完整训练流程
# ================================================================
def train_model(model, train_loader, val_loader, model_name="model"):
    # 损失函数
    if USE_LABEL_SMOOTHING:
        criterion = LabelSmoothingCrossEntropy(smoothing=LABEL_SMOOTHING)
        print(f"使用 Label Smoothing (smoothing={LABEL_SMOOTHING})")
    else:
        criterion = nn.CrossEntropyLoss()
        print("使用 CrossEntropyLoss")

    print("=" * 60)
    print(f"训练: {model_name}")
    print(f"设备: {DEVICE} | Epochs: {NUM_EPOCHS} | Batch: {BATCH_SIZE}")
    print(f"优化器: {OPTIMIZER} | LR: {LEARNING_RATE} | Weight Decay: {WEIGHT_DECAY}")
    if USE_LR_SCHEDULER:
        print(f"学习率调度: {LR_SCHEDULER}")
    print("=" * 60)

    model = model.to(DEVICE)
    optimizer = get_optimizer(model)
    scheduler = get_scheduler(optimizer, steps_per_epoch=len(train_loader))
    early_stopping = EarlyStopping(patience=PATIENCE, min_delta=MIN_DELTA) if USE_EARLY_STOPPING else None

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}
    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n[Epoch {epoch}/{NUM_EPOCHS}]")

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, epoch, scheduler)
        val_loss, val_acc = validate(model, val_loader, criterion)

        current_lr = optimizer.param_groups[0]['lr']
        if scheduler is not None and not isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.2f}% | LR: {current_lr:.6f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if SAVE_BEST_MODEL:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                }, f"{RESULTS_DIR}/{model_name}_best.pth")
                print(f"  -> 保存最佳模型 (Val Acc: {val_acc:.2f}%)")

        if early_stopping is not None and early_stopping(val_loss, model):
            print(f"\n早停触发！在第 {epoch} 轮停止")
            model.load_state_dict(early_stopping.best_model_state)
            break

    elapsed = time.time() - start_time
    print("=" * 60)
    print(f"训练完成！耗时: {elapsed/60:.1f} 分钟 | 最佳 Val Acc: {best_val_acc:.2f}%")
    print("=" * 60)

    return history


if __name__ == "__main__":
    from models.cnn import BasicCNN
    from utils.data_loader import get_data_loaders

    print("快速测试训练流程 (1 epoch)...")
    import config
    config.NUM_EPOCHS = 2
    config.USE_EARLY_STOPPING = False

    train_loader, val_loader, _ = get_data_loaders(use_augmentation=False)
    model = BasicCNN()
    history = train_model(model, train_loader, val_loader, model_name="test")
    print(f"History keys: {list(history.keys())}")
