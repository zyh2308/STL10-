# STL-10 图像分类项目

基于卷积神经网络（CNN）的图像分类实现，适用于人工智能原理课程项目 2。

## 项目特点

- **基础模型**: 5 层卷积 + 3 层池化（满足 ≥3卷积 + ≥1池化）
- **3 组优化对比实验**，对应作业 3 个优化角度
- **完整评估**: Loss/Accuracy 曲线、混淆矩阵、分类报告
- **可解释性**: Grad-CAM 可视化
- **GPU 优化**: 针对 RTX 2050 4GB 显存优化

## 项目结构

```
project2_cnn/
├── config.py                   # 全局配置
├── main.py                     # 主程序（基础模型训练+评估）
├── README.md                   # 本文件
├── run.sh                      # 交互式启动脚本
├── models/
│   └── cnn.py                  # CNN 模型（BasicCNN / OptimizedCNN / AvgPool变体）
├── utils/
│   ├── data_loader.py          # 数据加载 & 增强
│   ├── train.py                # 训练流程（含早停、调度器、LabelSmoothing）
│   └── evaluate.py             # 评估指标
├── visualization/
│   └── plot.py                 # 可视化（曲线、混淆矩阵、Grad-CAM）
├── experiments/
│   └── compare_models.py       # 3 组优化对比实验
└── results/                    # 输出结果
```

## 快速开始

### 1. 环境要求

```bash
Python 3.8+
PyTorch 1.10+ (需 CUDA)
torchvision  numpy  scikit-learn  matplotlib  seaborn  tqdm
```

### 2. 安装依赖

```bash
pip install torch torchvision matplotlib numpy scikit-learn seaborn tqdm
```

### 3. 运行基础模型

```bash
cd project2_cnn
python main.py
```

### 4. 运行对比实验

```bash
# 全部 3 组（预计 1.5~2.5 小时）
python experiments/compare_models.py

# 单独运行某一组
python experiments/compare_models.py --exp 1   # 数据增强
python experiments/compare_models.py --exp 2   # 模型结构
python experiments/compare_models.py --exp 3   # 训练策略
```

## 实验设计（3 组）

| 实验 | 对照组 | 优化组 | 对应作业角度 |
|------|--------|--------|-------------|
| ① 数据增强 | 无增强 | RandomCrop + Flip + ColorJitter | 数据处理 |
| ② 模型结构 | BasicCNN (5.7M, 无正则化) | BN + Dropout + LeakyReLU (2.5M) | 模型结构改进 |
| ③ 训练策略 | CE + Adam | LabelSmoothing + AdamW + CosineAnnealingLR | 超参数调优 |

## 预计训练时间

| 内容 | 时间 (RTX 2050) |
|------|-----------------|
| `main.py` (单模型 80 epochs) | ~25-35 分钟 |
| 单组对比实验 (2×80 epochs) | ~50-70 分钟 |
| 全部 3 组 | ~1.5-2.5 小时 |

## 评分要点

| 作业要求 | 实现 |
|---------|------|
| ≥3卷积层 + ≥1池化层 | `models/cnn.py` BasicCNN (5+3) |
| PyTorch 实现 | 全部代码 |
| Loss/Accuracy 曲线 + 过拟合分析 | `visualization/plot.py` |
| 测试集评估报告 (P/R/F1/混淆矩阵) | `utils/evaluate.py` |
| ≥3 个角度优化对比 | `experiments/compare_models.py` (3 组) |
| Grad-CAM 可解释性 | `visualization/plot.py` |
