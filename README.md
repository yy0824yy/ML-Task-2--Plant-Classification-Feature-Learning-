# Task 2: Plant Classification (Feature Learning)

## Implementation Details (Methodology)

本项目采用 **深度迁移学习 (Deep Transfer Learning)** 与 **多模型集成 (Bagging Ensemble)** 策略，针对植物幼苗图像进行精细化分类。

### 1. Model Architecture
我们采用了多种先进的卷积神经网络 (CNN) 架构作为 Backbone，利用 ImageNet 预训练权重加速收敛并提取鲁棒特征：
*   **ConvNeXt (Base/Tiny)**: 纯卷积架构的现代复兴，具有Transformer级别的性能。
*   **ResNet18**: 经典的残差网络，兼顾速度与精度，作为基准对比。
*   *Transfer Learning*: 移除原始分类头，根据数据集类别数重构全连接层。

### 2. Data Augmentation Strategy
为了应对植物图像的多样性（如光照、角度、遮挡），我们设计了强力的数据增强流水线 (`data.py`)：
*   **Geometric**: 随机缩放裁剪 (RandomResizedCrop)、水平/垂直翻转 (针对俯拍视角优)、随机旋转 (±30°)。
*   **Color**: 亮度、对比度、饱和度抖动 (ColorJitter)。
*   **Regularization**: RandomErasing (随机擦除) / Mixup (混合样本增强)，有效防止过拟合，增强模型对遮挡的鲁棒性。

### 3. Training Strategy
*   **K-Fold Cross Validation**: 采用 **5-Fold Stratified Cross Validation**，确保每个 fold 的类别分布一致，充分利用有限的训练数据。
*   **Optimization**:
    *   **Optimizer**: AdamW (Weight Decay=0.01)。
    *   **Scheduler**: CosineAnnealingLR (余弦退火学习率)，使模型在后期能跳出局部最优。
    *   **Loss Function**: CrossEntropyLoss with Label Smoothing (0.05)，减少模型过度自信。

### 4. Ensemble Inference
最终预测阶段采用了 **Test-Time Augmentation (TTA)** 和 **Model Ensemble**：
*   **TTA**: 测试时对图像进行水平翻转预测，并与原图预测取平均。
*   **Ensemble**: 融合所有模型 (如 ConvNeXt + ResNet) 在所有 Fold (共 N models × 5 folds) 的 Softmax 概率，通过 **Logits Averaging** 得到最终结果，显著提升了 F1 Score。

## Schedule
*   **Start:** Nov 27, 2025
*   **Close:** Dec 11, 2025

## File Structure
```
.
├── dataset-for-task2/          # 数据集目录
│   ├── train/                  # 训练集 (按类别分文件夹)
│   └── test/                   # 测试集
├── outputs_kfold/              # 训练输出 (checkpoint, metrics)
├── train_kfold.py              # K-Fold 训练脚本
├── kfold_ensemble_predict.py   # 模型集成预测脚本
├── model.py                    # 模型定义
├── data.py                     # 数据处理与增强
├── utils.py                    # 工具函数
└── ...
```

## Usage

### 1. Environment Setup
请确保安装了以下依赖库：
*   Python 3.x
*   PyTorch, Torchvision
*   Numpy, Pandas, Scikit-learn
*   Tqdm, Pillow

### 2. Training (K-Fold Cross Validation)
运行 `train_kfold.py` 进行 K-Fold 交叉验证训练。支持同时训练多个模型结构。

```bash
# 示例：训练 convnext_tiny 和 resnet18，使用的是 5 折交叉验证
python train_kfold.py \
  --data-dir dataset-for-task2 \
  --models convnext_tiny resnet18 \
  --n-splits 5 \
  --batch-size 32 \
  --epochs 40 \
  --image-size 320
```

**参数说明:**
*   `--data-dir`: 数据集根目录路径 (包含 train/ test/)
*   `--models`: 要训练的模型列表 (空格分隔)
*   `--n-splits`: K-Fold 折数 (默认 5)
*   `--output-dir`: 检查点保存路径 (默认 outputs_kfold)

### 3. Inference (Ensemble Prediction)
训练完成后，使用 `kfold_ensemble_predict.py` 整合所有 Fold 的模型进行集成预测。

```bash
# 示例：使用训练好的 convnext_tiny 和 resnet18 进行集成预测
python kfold_ensemble_predict.py \
  --data-dir dataset-for-task2 \
  --models convnext_tiny resnet18 \
  --image-size 320 \
  --output submission.csv
```

**策略:**
该脚本会自动读取 `outputs_kfold/` 下对应模型的所有 fold 权重，对测试集进行预测并取平均值 (Logits Averaging)，可以包含 TTA (Test Time Augmentation)。

## Citation
neucx11. 任务二：植物分类（特征学习）. https://kaggle.com/competitions/neu-plant-seedling-classification-num2-2025, 2025. Kaggle.
