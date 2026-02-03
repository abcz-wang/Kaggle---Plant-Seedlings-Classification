import torch.nn as nn
from torchvision import models


def get_vit_transfer(
    num_classes: int,
    backbone: str = "vit_b_16",
    fine_tune: bool = True,
    use_pretrained: bool = True,
):
    """
    Vision Transformer (ViT) 的迁移学习封装函数。

    论文参考：
    Dosovitskiy et al., "An Image is Worth 16x16 Words", ICLR 2021
	论文中讲到 ViT 对数据量要求极高，因此本项目采用迁移学习策略，利用 ImageNet 权重
    弥补小样本训练的不足。
    Args:
        num_classes:
            最终分类类别数（由数据集决定）
        backbone:
            ViT 主干结构，可选：
            - vit_b_16：patch=16，推荐，精度较高
            - vit_b_32：patch=32，速度更快，精度略低
        fine_tune:
            是否对整个 ViT 网络进行微调
            True  -> 所有参数参与训练
            False -> 只训练分类头（heads）
        use_pretrained:
            是否使用 ImageNet 预训练权重

    """

    #  构建 ViT backbone 
    if backbone == "vit_b_16":
        weights = models.ViT_B_16_Weights.DEFAULT if use_pretrained else None
        model = models.vit_b_16(weights=weights)
    elif backbone == "vit_b_32":
        weights = models.ViT_B_32_Weights.DEFAULT if use_pretrained else None
        model = models.vit_b_32(weights=weights)
    else:
        raise ValueError("backbone must be 'vit_b_16' or 'vit_b_32'")


    # ViT 的分类头在 model.heads.head
    old_head: nn.Linear = model.heads.head
    in_features = old_head.in_features

    # 用新的 Linear 层替换原来的 ImageNet 1000 类 head
    model.heads.head = nn.Linear(in_features, num_classes)

    #  微调策略 
    if fine_tune:
        # 全参数参与训练
        for p in model.parameters():
            p.requires_grad = True
    else:
        # 只训练 heads，其余 backbone 冻结
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("heads")

    return model
