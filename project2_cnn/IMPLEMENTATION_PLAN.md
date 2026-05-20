# 实施计划

## 修改清单

### config.py
- [x] 方案1: 添加缩减版模型配置
- [x] 方案2: 增强数据增强参数
- [x] 方案4: 改进学习率调度配置 (OneCycleLR)
- [x] 方案6: 添加Dropout2d配置、GAP配置
- [x] 方案7: 调整WEIGHT_DECAY和PATIENCE

### models/cnn.py
- [x] 方案1: 创建 ReducedCNN (小容量模型)
- [x] 方案6: 添加GAP版本、增强正则化

### utils/data_loader.py
- [x] 方案2: 添加更强的数据增强 (RandomRotation, RandomAffine, RandomErasing, GaussianBlur)
- [x] 方案5: 添加Mixup函数

### utils/train.py
- [x] 方案3: CrossEntropyLoss添加label_smoothing
- [x] 方案4: 添加OneCycleLR调度器
- [x] 方案5: 训练循环集成Mixup

### visualization/gradcam_vis.py
- [x] 实现Grad-CAM可视化

### main.py
- [x] 更新主程序使用改进后的配置

### experiments/compare_models.py
- [x] 更新对比实验
