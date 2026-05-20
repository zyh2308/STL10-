#!/bin/bash
# STL-10 CNN 快速启动脚本

echo "========================================="
echo "  STL-10 CNN 图像分类项目"
echo "========================================="
echo ""

python3 -c "
import torch
print(f'PyTorch {torch.__version__}  |  CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
" 2>/dev/null
echo ""

echo "选择运行模式:"
echo "  1. 基础模型训练 (BasicCNN, 80 epochs)"
echo "  2. 对比实验: 数据增强 (实验1)"
echo "  3. 对比实验: 模型结构 (实验2)"
echo "  4. 对比实验: 训练策略 (实验3)"
echo "  5. 全部 3 组对比实验 (约1.5-2.5小时)"
echo "  6. 仅评估已训练模型"
echo ""
read -p "请输入选项 [1-6]: " choice

cd "$(dirname "$0")"

case $choice in
    1) python3 main.py ;;
    2) python3 experiments/compare_models.py --exp 1 ;;
    3) python3 experiments/compare_models.py --exp 2 ;;
    4) python3 experiments/compare_models.py --exp 3 ;;
    5) python3 experiments/compare_models.py ;;
    6)
        python3 -c "
import torch
from models.cnn import get_model
from utils.data_loader import get_data_loaders
from utils.evaluate import evaluate_model

model = get_model('basic')
ckpt = torch.load('results/basic_cnn_best.pth', map_location='cpu')
model.load_state_dict(ckpt['model_state_dict'])
print(f'已加载模型 (Val Acc: {ckpt[\"val_acc\"]:.2f}%)')

_, _, test_loader = get_data_loaders(use_augmentation=False)
evaluate_model(model, test_loader, model_name='basic_cnn_loaded')
" ;;
    *) echo "无效选项" ;;
esac

echo ""
echo "========================================="
echo "完成！结果保存在 results/ 目录"
echo "========================================="
