# Plant Seedlings Classification（大作业）

本项目用于完成 Kaggle **Plant Seedlings Classification** 多分类图像识别任务
我们实现了三种不同架构的深度学习模型进行对比实验：
1. **Custom BasicCNN**: 从零搭建的 4 层卷积神经网络，作为 Baseline。
2. **ResNet Transfer**: 基于残差网络的迁移学习，利用深层特征提取能力。
3. **Vision Transformer (ViT)**: 引入 Self-Attention 机制，探索非卷积架构的性能上限。


## 1. 代码运行方式
> 数据目录约定：`./data/train/<class_name>/*.png` 与 `./data/test/*.png`
> ##  环境依赖
* Python 3.8+
* PyTorch 1.12+ (支持CUDA)
* torchvision
* numpy, pandas, matplotlib 
### 1.1 模型1：Basic CNN
- 训练：`python ./train.py`
- 预测：`python ./predict.py`
- 输出：`submission_basic_cnn.csv`

### 1.2 模型2：ResNet 迁移学习
- 训练：`python ./train_resnet.py`
- 预测：`python ./predict_resnet.py`
- 输出：`submission_resnet.csv`

### 1.3 模型3：ViT 迁移学习
- 训练：`python ./train_vit.py`
- 预测：`python ./predit_vit.py`
- 输出：`submission_vit.csv`

## 2. 参数调优记录
### 2.1 Basic CNN 调参
> 基础 CNN 验证准确率约 86%，存在过拟合与收敛不够稳定的问题。

**原始网络关键结构：**
调参数：CNN准确率只有86，basic_CNN,原参数：		
		self.conv1 = nn.Conv2d(3,32,kernel_size=3,padding=1)
		self.bn1 = nn.BatchNorm2d(32)
		self.pool = nn.MaxPool2d(2,2)
		self.conv2 = nn.Conv2d(32,64,kernel_size=3,padding=1)
		self.bn2 = nn.BatchNorm2d(64)
		self.conv3 = nn.Conv2d(64,128,kernel_size=3,padding=1)
		self.bn3 = nn.BatchNorm2d(128)
		#forward前向传播时，先展平
		self.fc1 = nn.Linear(128*28*28,512)
		self.dropout = nn.Dropout(0.5)
		self.fc2 = nn.Linear(512,out_features=num_classes)
**改动点：**
1. **增加初始通道数到 64**，并加深网络容量，使特征表达更强  
2. **使用平均池化替代展平**  
3. optimizer 增加 `weight_decay`  
4. loss 增加 `label_smoothing=0.1`
5. 增加 scheduler 动态调整学习率
**继续修改**

**引入 Early Stopping (早停机制)**
* **策略**：设定 `patience=10`。如果验证集准确率连续 10 个 Epoch 不再上升，则自动停止训练。
* **效果**：避免了模型在训练后期“死记硬背”训练数据，同时节省了约 40% 的无效训练时间。

**优化器升级 (Adam -> AdamW)**
* **策略**：将优化器更换为 `AdamW`，并配合 `weight_decay=1e-2`。
* **效果**：相比标准 Adam，AdamW 将权重衰减与梯度更新解耦，进一步抑制了过拟合。

**权重初始化**
* **策略**：在 `__init__` 中增加 `Kaiming Initialization`。
* **效果**：针对 ReLU 激活函数优化初始权重分布，加速了模型收敛速度。
  
## 2.4 训练过程记录与可视化（Loss 曲线 & Confusion Matrix）

为了满足汇报 PPT 对“训练过程展示”和“分类错误分析”的要求，我们在三个训练脚本中增加了**训练记录导出**与**自动画图保存**功能。训练结束后会在 `checkpoints/plots/` 下生成 PNG 图片，可直接插入 PPT。

> 说明：绘图使用 `matplotlib`（保存图片模式）+ `sklearn.metrics` 的混淆矩阵工具。为避免 Windows/无图形界面环境报错，脚本中设置了 `matplotlib.use("Agg")`。
>
### 2.4.1 BasicCNN（train.py）新增的绘图函数

在 `train.py` 中新增并调用了以下函数（均在文件顶部定义）：

- `save_history_csv(path, rows)`  
  将每个 epoch 的训练信息保存为 CSV（字段：`epoch, lr, train_loss, val_loss, val_acc`）

- `plot_loss_curve(history_rows, out_png, title)`  
  读取 `history_rows`，绘制 **train_loss / val_loss** 曲线并保存为 PNG

- `plot_loss_compare(csv_a, csv_b, out_png, title, label_a="BasicCNN", label_b="ResNet")`  
  读取两份 history CSV，将 BasicCNN 与 ResNet 的 **loss 曲线进行对比**，生成一张对比图（用于 PPT 的“模型对比”页）

- `save_confusion_matrix(y_true, y_pred, classes, out_png, title)`  
  使用 `confusion_matrix` + `ConfusionMatrixDisplay` 生成验证集的混淆矩阵并保存为 PNG  
  （为了更清晰，关闭了数值显示 `include_values=False`，类别多时 PPT 更容易看）

训练结束后会生成：

- `checkpoints/history_basic_cnn.csv`
- `checkpoints/plots/loss_basic_cnn.png`
- `checkpoints/plots/cm_basic_cnn.png`
- 若 `checkpoints/history_resnet.csv` 已存在，还会额外生成：  
  - `checkpoints/plots/loss_compare_basiccnn_resnet.png`

> 混淆矩阵采用 **best 权重**重新跑一遍验证集生成：补充说明“不是用最后一轮权重”，更公平。

### 2.4.2 ResNet（train_resnet.py）新增的绘图/函数

`train_resnet.py` 中加入了一组同功能的辅助函数（命名带下划线，避免与原逻辑冲突）：

- `_save_history_csv(...)`
- `_plot_loss_curve(...)`
- `_plot_loss_compare(...)`
- `_save_confusion_matrix(...)`

训练结束后会生成：

- `checkpoints/history_resnet.csv`
- `checkpoints/plots/loss_resnet.png`
- `checkpoints/plots/cm_resnet.png`
- 若 `checkpoints/history_basic_cnn.csv` 已存在，会额外生成：  
  - `checkpoints/plots/loss_compare_basiccnn_resnet.png`

### 2.4.3 ViT（train_vit.py）新增的绘图函数

`train_vit.py` 同样增加了训练记录与绘图：

- `_save_history_csv(...)`
- `_plot_loss_curve(...)`
- `_save_confusion_matrix(...)`

训练结束后会生成：

- `checkpoints/history_vit.csv`
- `checkpoints/plots/loss_vit.png`
- `checkpoints/plots/cm_vit.png`

### 2.4.4 PPT 放图建议
1. **Loss 曲线对比（BasicCNN vs ResNet）**：使用 `loss_compare_basiccnn_resnet.png`  
   - 建议在同一页展示，并在旁边一句话总结：谁收敛更快、谁更稳定、谁后期 val_loss 更低（泛化更好）

2. **混淆矩阵（Confusion Matrix）**：建议放最强模型（ViT 或 ResNet）的 `cm_*.png`  
   - 指出最容易混淆的类别对（例如某两类草苗形态相近）会更有说服力

## 3. ViT 训练不稳定问题修复记录
## ViT 训练不稳定问题修复记录
在最初版本中，ViT 训练表现为 **验证集 Acc/F1 波动大、提升慢甚至回退**。典型日志如下：
```
Start Training ViT...
Epoch 001 | Loss 2.5712 | Val Acc 11.79% | Val F1(macro) 2.40% | LR 1.99e-04
Epoch 002 | Loss 2.2870 | Val Acc 26.84% | Val F1(macro) 12.71% | LR 1.95e-04
Epoch 003 | Loss 2.1856 | Val Acc 22.95% | Val F1(macro) 9.38% | LR 1.89e-04
Epoch 004 | Loss 2.2719 | Val Acc 10.95% | Val F1(macro) 4.38% | LR 1.81e-04
```
现象：ViT 训练时验证集 Acc/F1 波动大，提升慢甚至回退。

### 定位
- 训练脚本中 `use_pretrained=False`，意味着 ViT 从头训练（随机初始化）。
  对 Plant Seedlings 这种规模不大的数据集，**从零训练 ViT 很难稳定收敛**，常见表现就是指标极不稳定、提升缓慢。

### 修复方案
为了解决不稳定与低精度问题，我们对 `train_vit.py` 做了三项关键改动:
1. **开启 ImageNet 预训练**：`use_pretrained=True`
2. **分阶段训练**：先 `fine_tune=False` 只训练分类头 2 个 epoch（warmup），再解冻全网进行微调
3. **差分学习率**：backbone 用更小 lr，head 用更大 lr（例如 head_lr = 5 × backbone_lr）

### 3.4 修复后效果（实测日志）
修复后模型表现立刻变得 **稳定且精度快速上升**：

```
Start Training ViT (pretrained + staged finetune)...
Epoch 001 | Loss 1.8743 | Val Acc 65.26% | Val F1(macro) 58.68% | LR(backbone/head) 9.94e-05/4.97e-04
Epoch 002 | Loss 1.3779 | Val Acc 74.21% | Val F1(macro) 68.76% | LR(backbone/head) 9.76e-05/4.88e-04
Unfreeze backbone at epoch 3 -> full fine-tune
Epoch 003 | Loss 0.9725 | Val Acc 91.16% | Val F1(macro) 88.84% | LR(backbone/head) 9.92e-05/4.96e-04
Epoch 004 | Loss 0.6950 | Val Acc 95.37% | Val F1(macro) 94.71% | LR(backbone/head) 9.70e-05/4.85e-04
Epoch 005 | Loss 0.6487 | Val Acc 95.79% | Val F1(macro) 95.45% | LR(backbone/head) 9.34e-05/4.67e-04
```

**结论：**
- 开启预训练 + 分阶段微调 + 差分学习率，显著改善了 ViT 在小数据集上的收敛与稳定性  
- 从第 3 轮解冻开始，Acc/F1 出现“跳跃式上升”，符合迁移学习的预期：head 先对齐，backbone 再精调

## 4. 模型优劣分析

- **Basic CNN）**  
  优点：速度快、实现简单；缺点：上限低、对复杂背景鲁棒性一般，易过拟合

- **ResNet 迁移学习（CNN 预训练）**  
  优点：在小数据集上非常稳，收敛快；缺点：对全局关系建模相对弱

- **ViT 迁移学习（Transformer 预训练）**  
  优点：全局建模能力强，上限高；缺点：若从零训练会非常不稳，小数据集必须依赖预训练与合适的微调策略  
  我们通过“预训练 + warmup + 差分 lr”解决了不稳定问题，并拿到了明显更高更稳的验证指标。

  ## 新加入了demo_model.py 现场演示用，它会随机抽取/train中的一张图片用三种模型来预测，输出预测类别。
--model指定模型：basic resnet vit --seed 123设置随机数种子 --show 可视化输出 --repeat 5 重复5次选择不同图片
  使用：
python demo_model.py --model basic --repeat 3 --show
python demo_model.py --model resnet --repeat 3 --show
python demo_model.py --model vit  --repeat 3 --show
