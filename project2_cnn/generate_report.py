#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成包含专业术语详细解释的实验报告（DOCX格式）
"""

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

def add_term_explanation(doc, term, explanation):
    """添加术语解释"""
    p = doc.add_paragraph()
    p.add_run(term).bold = True
    p.add_run(f'：{explanation}')
    return p

def main():
    # 创建文档
    doc = Document()
    
    # 设置标题
    title = doc.add_heading('STL-10图像分类实验报告', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    subtitle = doc.add_paragraph('基于卷积神经网络的图像分类实现与优化')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    doc.add_paragraph()
    
    # ============ 第一章：基础模型 ============
    doc.add_heading('一、基础模型（BasicCNN）', 1)
    
    # 摘要
    abstract = doc.add_paragraph()
    abstract.add_run('【摘要】').bold = True
    abstract.add_run('本实验基于PyTorch框架，构建了满足课程要求的卷积神经网络（Convolutional Neural Network, CNN）。')
    abstract.add_run('CNN是一种前馈神经网络，通过卷积层提取局部特征，利用池化层（Pooling Layer）降低特征维度，')
    abstract.add_run('最终通过全连接层（Fully Connected Layer）完成分类。')
    
    doc.add_heading('1.1 模型架构', 2)
    p = doc.add_paragraph()
    p.add_run('采用5层卷积+3层池化的基础架构，参数量约5.7M。其中，')
    p.add_run('卷积层（Convolutional Layer）').bold = True
    p.add_run('通过滑动窗口提取图像局部特征；')
    p.add_run('池化层（Pooling Layer）').bold = True
    p.add_run('采用下采样操作降低特征图分辨率，减小计算量并增强平移不变性。')
    
    # 架构表格
    table = doc.add_table(rows=12, cols=3)
    table.style = 'Light Grid Accent 1'
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = '层级'
    hdr_cells[1].text = '配置'
    hdr_cells[2].text = '输出尺寸'
    
    layers = [
        ('Conv1', '3×3, 32ch', '96×96'),
        ('Pool1', 'MaxPool 2×2', '48×48'),
        ('Conv2', '3×3, 64ch', '48×48'),
        ('Pool2', 'MaxPool 2×2', '24×24'),
        ('Conv3', '3×3, 128ch', '24×24'),
        ('Conv4', '3×3, 256ch', '24×24'),
        ('Pool3', 'MaxPool 2×2', '12×12'),
        ('Conv5', '3×3, 512ch', '12×12'),
        ('FC1', '512×12×12 → 512', '-'),
        ('FC2', '512 → 10', '-'),
    ]
    
    for i, (layer, cfg, size) in enumerate(layers, 1):
        row = table.rows[i]
        row.cells[0].text = layer
        row.cells[1].text = cfg
        row.cells[2].text = size
    
    doc.add_paragraph()
    
    doc.add_heading('1.2 训练曲线与过拟合分析', 2)
    p = doc.add_paragraph()
    p.add_run('过拟合（Overfitting）').bold = True
    p.add_run('指模型在训练集上表现良好但泛化能力较差的现象，通常由模型容量过大或训练数据不足引起。')
    p.add_run('训练过程中通过监控验证集（Validation Set）性能来检测过拟合。')
    
    doc.add_paragraph('从训练曲线可观察到：', style='List Bullet')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('验证准确率峰值约54%，随后不再显著提升')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('过拟合显著：训练集准确率持续上升至90%+，与验证集差距达35%以上')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('验证Loss在第30epoch后开始上升，模型明显过拟合')
    
    # 插入图片
    doc.add_paragraph()
    doc.add_paragraph('【图：训练曲线（Loss + Accuracy + 过拟合分析）】', style='Intense Quote')
    try:
        doc.add_picture('results/basic_cnn_curves.png', width=Inches(6.5))
    except:
        doc.add_paragraph('[图片：results/basic_cnn_curves.png]')
    
    doc.add_heading('1.3 测试集评估', 2)
    
    # 结果表格
    result_table = doc.add_table(rows=4, cols=2)
    result_table.style = 'Light Grid Accent 1'
    result_table.rows[0].cells[0].text = '指标'
    result_table.rows[0].cells[1].text = '数值'
    result_table.rows[1].cells[0].text = '整体准确率'
    result_table.rows[1].cells[1].text = '54.00%'
    result_table.rows[2].cells[0].text = 'Top-3准确率'
    result_table.rows[2].cells[1].text = '81.50%'
    result_table.rows[3].cells[0].text = 'Macro F1'
    result_table.rows[3].cells[1].text = '53.43%'
    
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run('Top-3准确率').bold = True
    p.add_run('指模型预测概率最高的3个类别中包含真实标签的比例，反映模型对正确答案的覆盖能力。')
    
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run('混淆矩阵（Confusion Matrix）').bold = True
    p.add_run('是评估分类模型性能的可视化工具，行表示真实类别，列表示预测类别。对角线元素越多，说明分类越准确。')
    
    doc.add_paragraph('类别表现呈现显著不均衡：', style='List Bullet')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('高准确率：airplane(87%)、ship(71%)、car(73%)')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('低准确率：cat(31%)、deer(34%)、dog(36%)、bird(45%)')
    
    doc.add_paragraph()
    doc.add_paragraph('【图：混淆矩阵热力图】', style='Intense Quote')
    try:
        doc.add_picture('results/basic_cnn_confusion_matrix.png', width=Inches(5))
    except:
        doc.add_paragraph('[图片：results/basic_cnn_confusion_matrix.png]')
    
    doc.add_paragraph()
    doc.add_paragraph('【图：各类别准确率柱状图】', style='Intense Quote')
    try:
        doc.add_picture('results/basic_cnn_per_class_acc.png', width=Inches(6))
    except:
        doc.add_paragraph('[图片：results/basic_cnn_per_class_acc.png]')
    
    # ============ 第二章：实验一 ============
    doc.add_page_break()
    doc.add_heading('二、实验一：数据增强（Data Augmentation）', 1)
    
    p = doc.add_paragraph()
    p.add_run('数据增强').bold = True
    p.add_run('（Data Augmentation）是通过对原始训练样本进行随机变换（如裁剪、翻转、颜色抖动等）生成新样本的方法，')
    p.add_run('旨在扩充训练数据多样性，提高模型泛化能力，同时不引入额外标注成本。')
    
    doc.add_heading('2.1 实验设计', 2)
    table2 = doc.add_table(rows=3, cols=2)
    table2.style = 'Light Grid Accent 1'
    table2.rows[0].cells[0].text = '组别'
    table2.rows[0].cells[1].text = '处理方式'
    table2.rows[1].cells[0].text = '对照组'
    table2.rows[1].cells[1].text = 'Resize → Normalize'
    table2.rows[2].cells[0].text = '优化组'
    table2.rows[2].cells[1].text = '+RandomCrop(padding=4) + RandomHorizontalFlip + ColorJitter'
    
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run('注：').bold = True
    p.add_run('RandomCrop（随机裁剪）')
    p.add_run('和')
    p.add_run('RandomHorizontalFlip（随机水平翻转）')
    p.add_run('增加了样本空间位置多样性；')
    p.add_run('ColorJitter（颜色抖动）')
    p.add_run('通过对亮度、对比度、饱和度的随机扰动增强颜色鲁棒性。')
    
    doc.add_heading('2.2 结果对比', 2)
    doc.add_paragraph('【图：数据增强对比（验证准确率曲线）】', style='Intense Quote')
    try:
        doc.add_picture('results/exp1_comparison_val_acc.png', width=Inches(6))
    except:
        doc.add_paragraph('[图片：results/exp1_comparison_val_acc.png]')
    
    doc.add_paragraph()
    doc.add_paragraph('【图：模型指标对比（Precision/Recall/F1）】', style='Intense Quote')
    try:
        doc.add_picture('results/exp1_model_metrics.png', width=Inches(6))
    except:
        doc.add_paragraph('[图片：results/exp1_model_metrics.png]')
    
    table3 = doc.add_table(rows=3, cols=4)
    table3.style = 'Light Grid Accent 1'
    table3.rows[0].cells[0].text = '指标'
    table3.rows[0].cells[1].text = '对照组'
    table3.rows[0].cells[2].text = '增强组'
    table3.rows[0].cells[3].text = '变化'
    table3.rows[1].cells[0].text = '准确率'
    table3.rows[1].cells[1].text = '54.30%'
    table3.rows[1].cells[2].text = '54.00%'
    table3.rows[1].cells[3].text = '-0.30%'
    table3.rows[2].cells[0].text = 'Macro F1'
    table3.rows[2].cells[1].text = '54.14%'
    table3.rows[2].cells[2].text = '54.31%'
    table3.rows[2].cells[3].text = '+0.17%'
    
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run('Precision（精确率）').bold = True
    p.add_run('表示模型预测为正的样本中真正为正的比例；')
    p.add_run('Recall（召回率）').bold = True
    p.add_run('表示真实为正的样本中被正确预测的比例。两者需权衡。')
    
    doc.add_heading('2.3 结论', 2)
    doc.add_paragraph('数据增强在本任务上效果不显著，原因分析：', style='List Bullet')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('STL-10原始数据集已具备足够多样性（10类×500张），增强收益有限')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('92×92原始分辨率下，RandomCrop增强幅度受限')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('基础CNN模型受限于表达能力瓶颈（54%基线），而非数据量瓶颈')
    
    doc.add_paragraph()
    doc.add_paragraph('【图：各类别对比】', style='Intense Quote')
    try:
        doc.add_picture('results/exp1_per_class_comparison.png', width=Inches(6.5))
    except:
        doc.add_paragraph('[图片：results/exp1_per_class_comparison.png]')
    
    # ============ 第三章：实验二 ============
    doc.add_page_break()
    doc.add_heading('三、实验二：模型结构优化', 1)
    
    p = doc.add_paragraph()
    p.add_run('模型结构优化').bold = True
    p.add_run('通过改进网络架构（如归一化层、正则化层）或调整连接方式（如残差连接）提升模型性能。')
    
    doc.add_heading('3.1 实验设计', 2)
    table4 = doc.add_table(rows=4, cols=2)
    table4.style = 'Light Grid Accent 1'
    table4.rows[0].cells[0].text = '组别'
    table4.rows[0].cells[1].text = '配置'
    table4.rows[1].cells[0].text = '对照组'
    table4.rows[1].cells[1].text = 'BasicCNN（无BN/Dropout，MaxPool）'
    table4.rows[2].cells[0].text = '优化组A'
    table4.rows[2].cells[1].text = '+BN + Dropout + LeakyReLU + MaxPool'
    table4.rows[3].cells[0].text = '优化组B'
    table4.rows[3].cells[1].text = '同上 + AvgPool'
    
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run('批归一化（Batch Normalization, BN）').bold = True
    p.add_run('：通过对每层输入进行标准化加速训练、稳定分布，允许使用更大学习率，兼具轻微正则化效果。')
    
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run('Dropout（随机失活）').bold = True
    p.add_run('：一种正则化技术，训练时以概率p（本实验取0.5）随机"关闭"神经元，')
    p.add_run('防止特征共适应，有效抑制过拟合。')
    
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run('LeakyReLU').bold = True
    p.add_run('：ReLU激活函数的改进版，在负值区域引入微小斜率(α=0.1)，解决传统ReLU"神经元死亡"问题。')
    
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run('最大池化（Max Pooling）').bold = True
    p.add_run('：取邻域内最大值，保留最强响应特征，增强特征不变性。')
    p.add_run('平均池化（Average Pooling）').bold = True
    p.add_run('：取邻域内均值，平滑特征图，但可能损失判别性信息。')
    
    doc.add_paragraph()
    doc.add_paragraph('关键优化：卷积通道压缩(512→256)，参数量从5.7M降至2.5M，降低模型复杂度。')
    
    doc.add_heading('3.2 结果对比', 2)
    doc.add_paragraph('【图：验证准确率对比（三组）】', style='Intense Quote')
    try:
        doc.add_picture('results/exp2_comparison_val_acc.png', width=Inches(6))
    except:
        doc.add_paragraph('[图片：results/exp2_comparison_val_acc.png]')
    
    doc.add_paragraph()
    doc.add_paragraph('【图：模型指标对比（三组P/R/F1）】', style='Intense Quote')
    try:
        doc.add_picture('results/exp2_model_metrics.png', width=Inches(6))
    except:
        doc.add_paragraph('[图片：results/exp2_model_metrics.png]')
    
    table5 = doc.add_table(rows=4, cols=4)
    table5.style = 'Light Grid Accent 1'
    table5.rows[0].cells[0].text = '模型'
    table5.rows[0].cells[1].text = '准确率'
    table5.rows[0].cells[2].text = '提升'
    table5.rows[0].cells[3].text = 'Top-3'
    table5.rows[1].cells[0].text = 'BasicCNN'
    table5.rows[1].cells[1].text = '53.80%'
    table5.rows[1].cells[2].text = '-'
    table5.rows[1].cells[3].text = '78.6%'
    table5.rows[2].cells[0].text = 'BN+Dropout+MaxPool'
    table5.rows[2].cells[1].text = '68.20%'
    table5.rows[2].cells[2].text = '+14.4%'
    table5.rows[2].cells[3].text = '90.1%'
    table5.rows[3].cells[0].text = 'BN+Dropout+AvgPool'
    table5.rows[3].cells[1].text = '65.00%'
    table5.rows[3].cells[2].text = '+11.2%'
    table5.rows[3].cells[3].text = '87.6%'
    
    doc.add_heading('3.3 关键发现', 2)
    doc.add_paragraph('', style='List Bullet')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('MaxPool vs AvgPool：').bold = True
    p.add_run('MaxPool保留最强特征，对细粒度分类更优（准确率差3.2%）。')
    
    doc.add_paragraph()
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('过拟合控制：').bold = True
    p.add_run('BN+Dropout组训练集准确率稳定在65%左右，与验证集差距缩至5%以内，')
    p.add_run('说明正则化技术有效缓解了模型过拟合。')
    
    doc.add_paragraph()
    doc.add_paragraph('【图：各类别对比（三组）】', style='Intense Quote')
    try:
        doc.add_picture('results/exp2_per_class_comparison.png', width=Inches(6.5))
    except:
        doc.add_paragraph('[图片：results/exp2_per_class_comparison.png]')
    
    # ============ 第四章：实验三 ============
    doc.add_page_break()
    doc.add_heading('四、实验三：训练策略优化', 1)
    
    p = doc.add_paragraph()
    p.add_run('训练策略优化').bold = True
    p.add_run('指通过改进损失函数、优化器选择、学习率调度等超参数调整方式，')
    p.add_run('在不改变模型架构的前提下提升训练效果。')
    
    doc.add_heading('4.1 实验设计', 2)
    table6 = doc.add_table(rows=3, cols=2)
    table6.style = 'Light Grid Accent 1'
    table6.rows[0].cells[0].text = '组别'
    table6.rows[0].cells[1].text = '配置'
    table6.rows[1].cells[0].text = '对照组'
    table6.rows[1].cells[1].text = 'CrossEntropy + Adam，无学习率调度'
    table6.rows[2].cells[0].text = '优化组'
    table6.rows[2].cells[1].text = 'LabelSmoothing(0.1) + AdamW + CosineAnnealingLR'
    
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run('标签平滑（Label Smoothing）').bold = True
    p.add_run('：将硬标签[0,1]转化为软标签[0.1,0.9]，防止模型对预测结果过度自信，')
    p.add_run('增强泛化能力。参数0.1表示对真实标签保留90%置信度，其余均匀分配给非目标类。')
    
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run('AdamW优化器：').bold = True
    p.add_run('Adam算法的改进版，将权重衰减（Weight Decay）与梯度更新解耦，')
    p.add_run('解决了Adam中L2正则化与自适应学习率的耦合问题，使正则化效果更稳定。')
    
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run('余弦退火（CosineAnnealingLR）').bold = True
    p.add_run('：学习率按照余弦函数曲线从初始值逐渐降至最小值，模拟模拟退火过程，')
    p.add_run('帮助模型跳出局部最优，在训练后期进行更精细的参数微调。')
    
    doc.add_paragraph()
    note = doc.add_paragraph()
    note.add_run('注：').bold = True
    note.add_run('实验组沿用实验二最优模型（BN+Dropout），以排除结构因素影响。')
    
    doc.add_heading('4.2 结果对比', 2)
    doc.add_paragraph('【图：训练策略对比（验证准确率）】', style='Intense Quote')
    try:
        doc.add_picture('results/exp3_comparison_val_acc.png', width=Inches(6))
    except:
        doc.add_paragraph('[图片：results/exp3_comparison_val_acc.png]')
    
    doc.add_paragraph()
    doc.add_paragraph('【图：模型指标对比（P/R/F1）】', style='Intense Quote')
    try:
        doc.add_picture('results/exp3_model_metrics.png', width=Inches(6))
    except:
        doc.add_paragraph('[图片：results/exp3_model_metrics.png]')
    
    table7 = doc.add_table(rows=3, cols=4)
    table7.style = 'Light Grid Accent 1'
    table7.rows[0].cells[0].text = '指标'
    table7.rows[0].cells[1].text = 'CE+Adam'
    table7.rows[0].cells[2].text = 'LS+AdamW+CosLR'
    table7.rows[0].cells[3].text = '变化'
    table7.rows[1].cells[0].text = '准确率'
    table7.rows[1].cells[1].text = '68.70%'
    table7.rows[1].cells[2].text = '66.90%'
    table7.rows[1].cells[3].text = '-1.8%'
    table7.rows[2].cells[0].text = 'Macro F1'
    table7.rows[2].cells[1].text = '68.77%'
    table7.rows[2].cells[2].text = '66.69%'
    table7.rows[2].cells[3].text = '-2.08%'
    
    doc.add_heading('4.3 结论', 2)
    doc.add_paragraph('优化训练策略反而导致性能下降，呈现过正则化特征：', style='List Bullet')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('LabelSmoothing+AdamW组合在本数据集上过于激进，')
    p.add_run('过度的正则化限制了模型对复杂特征的拟合能力。')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('CosineAnnealingLR导致学习率在后期过低，')
    p.add_run('模型未能充分收敛至最优解附近。')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('CE+Adam的硬标签监督更适合当前模型规模与数据量。')
    
    doc.add_paragraph()
    doc.add_paragraph('【图：各类别对比】', style='Intense Quote')
    try:
        doc.add_picture('results/exp3_per_class_comparison.png', width=Inches(6.5))
    except:
        doc.add_paragraph('[图片：results/exp3_per_class_comparison.png]')
    
    # ============ 第五章：ResNet18 ============
    doc.add_page_break()
    doc.add_heading('五、ResNet18深度优化', 1)
    
    doc.add_heading('5.1 实验配置', 2)
    p = doc.add_paragraph()
    p.add_run('残差网络（Residual Network, ResNet）').bold = True
    p.add_run('通过引入残差连接（Skip Connection）解决深度网络梯度消失问题，')
    p.add_run('允许构建更深的网络架构。ResNet18包含18层可训练参数，约11M参数量。')
    
    doc.add_paragraph('采用from-scratch训练（无预训练权重）：', style='List Bullet')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('架构：ResNet18残差网络(11M参数)')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('数据增强：RandomResizedCrop(224)、RandomRotation(15°)、ColorJitter')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('训练技巧：LabelSmoothing(0.1)、')
    p.add_run('Mixup(α=0.2)').bold = True
    
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run('Mixup').bold = True
    p.add_run('是一种数据混合增强技术，通过线性插值将两张训练样本及其标签按照比例λ混合生成新样本，')
    p.add_run('增强决策边界的平滑性，提升模型泛化能力。参数α=0.2控制Beta分布形状。')
    
    doc.add_paragraph()
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('OneCycleLR').bold = True
    p.add_run('：学习率从初始值线性上升至峰值后平滑下降至最小值的单周期策略，')
    p.add_run('配合动量（Momentum）的反向变化，加速收敛并减少过拟合。')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('优化器：AdamW(学习率1e-3, WeightDecay 1e-3)')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('Epochs：150')
    
    doc.add_heading('5.2 结果分析', 2)
    doc.add_paragraph('【图：ResNet18训练曲线】', style='Intense Quote')
    try:
        doc.add_picture('results/resnet18_opt_curves.png', width=Inches(6))
    except:
        doc.add_paragraph('[图片：results/resnet18_opt_curves.png]')
    
    table8 = doc.add_table(rows=3, cols=2)
    table8.style = 'Light Grid Accent 1'
    table8.rows[0].cells[0].text = '指标'
    table8.rows[0].cells[1].text = '数值'
    table8.rows[1].cells[0].text = '测试准确率'
    table8.rows[1].cells[1].text = '85.30%'
    table8.rows[2].cells[0].text = 'Macro F1'
    table8.rows[2].cells[1].text = '85.21%'
    
    doc.add_paragraph()
    doc.add_paragraph('各类别表现显著提升：最佳为truck(95%)、airplane(93%)、car(92%)；最差dog(67%)仍有大幅提升。')
    
    doc.add_paragraph()
    doc.add_paragraph('【图：混淆矩阵】', style='Intense Quote')
    try:
        doc.add_picture('results/resnet18_opt_confusion_matrix.png', width=Inches(5))
    except:
        doc.add_paragraph('[图片：results/resnet18_opt_confusion_matrix.png]')
    
    doc.add_paragraph()
    doc.add_paragraph('【图：各类别准确率】', style='Intense Quote')
    try:
        doc.add_picture('results/resnet18_opt_per_class_acc.png', width=Inches(6))
    except:
        doc.add_paragraph('[图片：results/resnet18_opt_per_class_acc.png]')
    
    doc.add_heading('5.3 梯度可视化与可解释性', 2)
    
    p = doc.add_paragraph()
    p.add_run('Grad-CAM（Gradient-weighted Class Activation Mapping）').bold = True
    p.add_run('是一种模型可解释性技术，通过计算目标类别对最后一层卷积的特征图梯度，')
    p.add_run('生成热力图可视化模型决策依据。色彩越红的区域表示对分类贡献越大。')
    
    doc.add_paragraph()
    doc.add_paragraph('对比观察：')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('BasicCNN的Grad-CAM热力分散，关注区域不明确，说明模型未学到有效判别特征')
    p = doc.add_paragraph(style='List Bullet')
    p.add_run('ResNet18的热力精准集中在物体主体：')
    p = doc.add_paragraph('  - bird：聚焦头部与翅膀区域', style='List Bullet 2')
    p = doc.add_paragraph('  - car/ship/truck：完整覆盖物体主体', style='List Bullet 2')
    p = doc.add_paragraph('  - cat/dog：虽仍存混淆，但激活区域更集中', style='List Bullet 2')
    
    doc.add_paragraph()
    doc.add_paragraph('【图：ResNet18 Grad-CAM可视化】', style='Intense Quote')
    try:
        doc.add_picture('results/resnet18_opt_gradcam.png', width=Inches(6.5))
    except:
        doc.add_paragraph('[图片：results/resnet18_opt_gradcam.png]')
    
    # ============ 第六章：综合对比 ============
    doc.add_page_break()
    doc.add_heading('六、综合对比', 1)
    
    doc.add_heading('6.1 性能演进', 2)
    table9 = doc.add_table(rows=6, cols=4)
    table9.style = 'Light Grid Accent 1'
    table9.rows[0].cells[0].text = '阶段'
    table9.rows[0].cells[1].text = '方法'
    table9.rows[0].cells[2].text = '准确率'
    table9.rows[0].cells[3].text = '相对提升'
    table9.rows[1].cells[0].text = '基线'
    table9.rows[1].cells[1].text = 'BasicCNN'
    table9.rows[1].cells[2].text = '54.0%'
    table9.rows[1].cells[3].text = '-'
    table9.rows[2].cells[0].text = '实验一'
    table9.rows[2].cells[1].text = '+数据增强'
    table9.rows[2].cells[2].text = '54.0%'
    table9.rows[2].cells[3].text = '0%'
    table9.rows[3].cells[0].text = '实验二'
    table9.rows[3].cells[1].text = '+BN+Dropout'
    table9.rows[3].cells[2].text = '68.2%'
    table9.rows[3].cells[3].text = '+14.2%'
    table9.rows[4].cells[0].text = '实验三'
    table9.rows[4].cells[1].text = 'LS+AdamW+CosLR'
    table9.rows[4].cells[2].text = '66.9%'
    table9.rows[4].cells[3].text = '-1.3%'
    table9.rows[5].cells[0].text = '深度'
    table9.rows[5].cells[1].text = 'ResNet18+Mixup'
    table9.rows[5].cells[2].text = '85.3%'
    table9.rows[5].cells[3].text = '+31.3%'
    
    doc.add_heading('6.2 关键结论', 2)
    p = doc.add_paragraph(style='List Number')
    p.add_run('结构改进 > 训练策略：').bold = True
    p.add_run('BN+Dropout带来14%+提升，是最重要的优化方向。')
    p = doc.add_paragraph(style='List Number')
    p.add_run('数据增强依赖任务场景：').bold = True
    p.add_run('STL-10原生数据充足时，传统增强收益有限。')
    p = doc.add_paragraph(style='List Number')
    p.add_run('残差连接突破瓶颈：').bold = True
    p.add_run('ResNet架构配合残差连接，将准确率从68%提升至85%。')
    p = doc.add_paragraph(style='List Number')
    p.add_run('正则化双刃剑：').bold = True
    p.add_run('过强的正则化(LS+AdamW)在当前规模模型上反而有害。')
    p = doc.add_paragraph(style='List Number')
    p.add_run('深度网络需配套策略：').bold = True
    p.add_run('ResNet的成功不仅在于残差结构，还需配合Mixup、OneCycleLR等训练技巧。')
    
    # ============ 参考文献 ============
    doc.add_page_break()
    doc.add_heading('七、参考文献', 1)
    doc.add_paragraph('[1] He K, Zhang X, Ren S, et al. Deep residual learning for image recognition[C]//CVPR. 2016: 770-778.')
    doc.add_paragraph('[2] Ioffe S, Szegedy C. Batch normalization: Accelerating deep network training by reducing internal covariate shift[C]//ICML. 2015: 448-456.')
    doc.add_paragraph('[3] Zhang H, Cisse M, Dauphin Y N, et al. mixup: Beyond empirical risk minimization[C]//ICLR. 2018.')
    doc.add_paragraph('[4] Srivastava N, Hinton G, Krizhevsky A, et al. Dropout: A simple way to prevent neural networks from overfitting[J]. JMLR, 2014, 15(1): 1929-1958.')
    doc.add_paragraph('[5] Loshchilov I, Hutter F. Decoupled weight decay regularization[C]//ICLR. 2019.')
    doc.add_paragraph('[6] Selvaraju R R, Cogswell M, Das A, et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization[C]//ICCV. 2017: 618-626.')
    
    # 添加页脚信息
    doc.add_paragraph()
    doc.add_paragraph()
    footer = doc.add_paragraph()
    footer.add_run('实验环境：Python 3.10, PyTorch 2.0, CUDA 11.8 | 硬件：NVIDIA RTX 2050 (4GB)').font.size = Pt(9)
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # 保存文档
    doc.save('/home/basic_AI/project2/人工智能原理课程项目2/project2_cnn/实验报告_详细版.docx')
    print('DOCX详细版报告已生成：实验报告_详细版.docx')

if __name__ == '__main__':
    main()
