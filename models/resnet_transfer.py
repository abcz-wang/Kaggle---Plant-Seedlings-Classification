import torch.nn as nn
from torchvision import models

# 预定义支持的主干网络及其默认权重
_RESNETS = {
	"resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
	"resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
	"resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
	"resnet101": (models.resnet101, models.ResNet101_Weights.DEFAULT),
}


def get_resnet_transfer(
	num_classes: int,
	fine_tune: bool = True,
	backbone: str = "resnet50",
	unfreeze_layers=("layer4",),
):
	"""构建 torchvision 预训练 ResNet 的迁移学习模型。
	利用 ImageNet 预训练权重加速收敛并提高精度。支持两种训练模式：
    1. fine_tune=False: 冻结主干，仅训练分类头。
    2. fine_tune=True: 解冻部分高层特征块（如 layer4），适应特定任务的数据分布。
	Args:
		num_classes: 输出类别数。
		fine_tune: True 则解冻指定层并微调；False 则只训练分类头。
		backbone: resnet18/34/50/101。
		unfreeze_layers: fine_tune=True 时，指定要解冻的高层特征块（例如 ('layer4',) 或 ('layer3','layer4')）。
	"""
	if backbone not in _RESNETS:
		raise ValueError(f"Unsupported backbone: {backbone}. Available: {list(_RESNETS.keys())}")

	model_fn, weights = _RESNETS[backbone]
	model = model_fn(weights=weights)

	# 替换分类头
	num_ftrs = model.fc.in_features
	model.fc = nn.Linear(num_ftrs, num_classes)

	# 冻结/解冻
	if fine_tune:
		trainable_prefixes = tuple(unfreeze_layers) + ("fc",)
		for name, param in model.named_parameters():
			param.requires_grad = name.startswith(trainable_prefixes)
	else:
		# 只训练 fc
		for name, param in model.named_parameters():
			param.requires_grad = name.startswith("fc")

	return model
