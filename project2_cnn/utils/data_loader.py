# -*- coding: utf-8 -*-
"""
数据加载器
包含数据预处理、数据增强、train/val 划分
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from config import (
    TRAIN_DIR, TEST_DIR, IMAGE_SIZE,
    TRAIN_VAL_SPLIT, BATCH_SIZE,
    RANDOM_CROP_PAD, RANDOM_HORIZONTAL_FLIP,
    COLOR_JITTER_BRIGHTNESS, COLOR_JITTER_CONTRAST,
    COLOR_JITTER_SATURATION, COLOR_JITTER_HUE,
    CLASS_NAMES
)


class STL10Dataset(Dataset):
    """STL-10 数据集类"""

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = CLASS_NAMES
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        self.samples = []
        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(class_dir, img_name)
                        self.samples.append((img_path, self.class_to_idx[class_name]))

        print(f"从 {root_dir} 加载了 {len(self.samples)} 张图像")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


def get_transforms(use_augmentation=False):
    """
    获取数据预处理和增强
    Args:
        use_augmentation: 是否开启数据增强
    """
    if use_augmentation:
        train_transform = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.RandomCrop(IMAGE_SIZE, padding=RANDOM_CROP_PAD),
            transforms.RandomHorizontalFlip(p=RANDOM_HORIZONTAL_FLIP),
            transforms.ColorJitter(
                brightness=COLOR_JITTER_BRIGHTNESS,
                contrast=COLOR_JITTER_CONTRAST,
                saturation=COLOR_JITTER_SATURATION,
                hue=COLOR_JITTER_HUE
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    val_test_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    return train_transform, val_test_transform


def get_data_loaders(use_augmentation=False):
    """
    获取 train / val / test 的 DataLoader
    Returns:
        train_loader, val_loader, test_loader
    """
    train_transform, val_test_transform = get_transforms(use_augmentation)

    # 训练集 7000 张
    full_train_dataset = STL10Dataset(TRAIN_DIR, transform=train_transform)

    # 80/20 划分
    train_size = int(TRAIN_VAL_SPLIT * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    # val 用无增强 transform
    val_dataset.dataset.transform = val_test_transform

    # 测试集
    test_dataset = STL10Dataset(TEST_DIR, transform=val_test_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=4, pin_memory=True)

    print(f"\n数据集划分:")
    print(f"  训练集: {len(train_dataset)} 张")
    print(f"  验证集: {len(val_dataset)} 张")
    print(f"  测试集: {len(test_dataset)} 张")

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    print("=" * 50)
    print("测试数据加载")

    train_loader, val_loader, test_loader = get_data_loaders(use_augmentation=False)
    images, labels = next(iter(train_loader))
    print(f"Batch: images={images.shape}, labels={labels.shape}")
    print(f"值范围: [{images.min():.2f}, {images.max():.2f}]")
    print(f"标签示例: {labels[:5].tolist()}")

    print("\n测试增强版本...")
    train_loader_aug, _, _ = get_data_loaders(use_augmentation=True)
    images_aug, labels_aug = next(iter(train_loader_aug))
    print(f"增强后 Batch: {images_aug.shape}")
