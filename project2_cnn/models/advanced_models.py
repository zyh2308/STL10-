# -*- coding: utf-8 -*-
"""
高级模型架构
ResNet 和 Vision Transformer (ViT)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import NUM_CLASSES, DROPOUT_RATE


# ==================== ResNet 架构 ====================

class BasicBlock(nn.Module):
    """ResNet基础残差块"""
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out += identity  # 残差连接
        out = self.relu(out)
        
        return out


class ResNet(nn.Module):
    """
    ResNet通用架构
    支持 ResNet-18 / ResNet-34
    """
    def __init__(self, block, layers, num_classes=NUM_CLASSES, dropout_rate=DROPOUT_RATE):
        super(ResNet, self).__init__()
        self.in_channels = 64
        
        # 初始卷积（适配96×96小图像，用3×3代替7×7）
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # 残差层
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        
        # 权重初始化
        self._initialize_weights()
        
    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion,
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )
            
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))
            
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        
        return x


def resnet18(num_classes=NUM_CLASSES, dropout_rate=DROPOUT_RATE):
    """ResNet-18 (11M参数量，适合4GB显存)"""
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes, dropout_rate)


def resnet34(num_classes=NUM_CLASSES, dropout_rate=DROPOUT_RATE):
    """ResNet-34 (21M参数量)"""
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes, dropout_rate)


# ==================== Vision Transformer (ViT) ====================

class PatchEmbedding(nn.Module):
    """图像分块嵌入"""
    def __init__(self, img_size=96, patch_size=8, in_channels=3, embed_dim=128):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2  # 96/8 = 12, 12*12=144 patches
        
        self.proj = nn.Conv2d(in_channels, embed_dim, 
                             kernel_size=patch_size, stride=patch_size)
        
    def forward(self, x):
        # x: [B, 3, 96, 96]
        x = self.proj(x)  # [B, embed_dim, 12, 12]
        x = x.flatten(2)  # [B, embed_dim, 144]
        x = x.transpose(1, 2)  # [B, 144, embed_dim]
        return x


class MultiHeadAttention(nn.Module):
    """多头自注意力"""
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim必须能被num_heads整除"
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, N, C = x.shape
        
        # 生成Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 注意力计算
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer编码器块"""
    def __init__(self, embed_dim, num_heads, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        x = x + self.attn(self.norm1(x))  # 残差
        x = x + self.mlp(self.norm2(x))   # 残差
        return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer (ViT)
    针对STL-10小数据集优化版本
    """
    def __init__(self, img_size=96, patch_size=8, in_channels=3, 
                 embed_dim=128, num_heads=4, depth=6, 
                 num_classes=NUM_CLASSES, dropout=0.1):
        super().__init__()
        
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches
        
        # 类别token和位置编码
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        
        # Transformer编码器
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout=dropout)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        
        # 初始化
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)
        
    def forward(self, x):
        B = x.shape[0]
        
        # 分块嵌入
        x = self.patch_embed(x)  # [B, 144, 128]
        
        # 添加类别token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, 128]
        x = torch.cat([cls_tokens, x], dim=1)  # [B, 145, 128]
        
        # 添加位置编码
        x = x + self.pos_embed
        x = self.dropout(x)
        
        # Transformer编码
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        x = x[:, 0]  # 取类别token
        x = self.head(x)
        return x


def vit_tiny(num_classes=NUM_CLASSES, dropout=0.1):
    """
    ViT-Tiny (2M参数量，超轻量级)
    embed_dim=128, depth=6, heads=4
    """
    return VisionTransformer(
        img_size=96, patch_size=8, embed_dim=128, 
        num_heads=4, depth=6, num_classes=num_classes, dropout=dropout
    )


def vit_small(num_classes=NUM_CLASSES, dropout=0.1):
    """
    ViT-Small (5M参数量)
    embed_dim=256, depth=8, heads=8
    """
    return VisionTransformer(
        img_size=96, patch_size=8, embed_dim=256, 
        num_heads=8, depth=8, num_classes=num_classes, dropout=dropout
    )


# ==================== 模型工厂 ====================

def get_advanced_model(model_name='resnet18', **kwargs):
    """
    获取高级模型
    Args:
        model_name: 'resnet18', 'resnet34', 'vit_tiny', 'vit_small'
    """
    models = {
        'resnet18': resnet18,
        'resnet34': resnet34,
        'vit_tiny': vit_tiny,
        'vit_small': vit_small,
    }
    
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    
    return models[model_name](**kwargs)


def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 测试所有模型
    print("=" * 60)
    print("测试高级模型")
    print("=" * 60)
    
    test_input = torch.randn(2, 3, 96, 96)
    
    for name in ['resnet18', 'resnet34', 'vit_tiny', 'vit_small']:
        model = get_advanced_model(name)
        params = count_parameters(model)
        output = model(test_input)
        
        print(f"\n{name}:")
        print(f"  参数量: {params:,} ({params/1e6:.2f}M)")
        print(f"  输出形状: {output.shape}")
        
    print("\n" + "=" * 60)
    print("所有模型测试通过!")
    print("=" * 60)
