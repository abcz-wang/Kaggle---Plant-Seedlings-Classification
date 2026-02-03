"""
train_vit.py
运行：
    python train_vit.py
"""
import os
import json
import csv

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from sklearn.metrics import f1_score

from dataset import get_dataloaders
from models.vit_transfer import get_vit_transfer

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def _save_history_csv(path, fieldnames, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_loss_curve(history_rows, out_png, title):
    # history_rows: list[dict] with keys 'epoch', 'train_loss', 'val_loss'(optional)
    epochs = [r["epoch"] for r in history_rows]
    train_loss = [r["train_loss"] for r in history_rows]
    val_loss = [r.get("val_loss") for r in history_rows]

    plt.figure()
    plt.plot(epochs, train_loss, label="train_loss")
    if all(v is not None for v in val_loss):
        plt.plot(epochs, val_loss, label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=200)
    plt.close()


def _plot_loss_compare(csv_a, csv_b, out_png, title, label_a="BasicCNN", label_b="ResNet"):
    # Both CSV are expected to have epoch + train_loss columns (val_loss optional)
    def _read(csv_path):
        rows = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append({
                    "epoch": int(r["epoch"]),
                    "train_loss": float(r["train_loss"]),
                    "val_loss": float(r["val_loss"]) if "val_loss" in r and r["val_loss"] != "" else None,
                })
        return rows

    ha = _read(csv_a)
    hb = _read(csv_b)

    ea = [r["epoch"] for r in ha]
    eb = [r["epoch"] for r in hb]

    plt.figure()
    plt.plot(ea, [r["train_loss"] for r in ha], label=f"{label_a} train_loss")
    plt.plot(eb, [r["train_loss"] for r in hb], label=f"{label_b} train_loss")

    # 若两者都有 val_loss，也一起画出来
    if all(r["val_loss"] is not None for r in ha):
        plt.plot(ea, [r["val_loss"] for r in ha], label=f"{label_a} val_loss")
    if all(r["val_loss"] is not None for r in hb):
        plt.plot(eb, [r["val_loss"] for r in hb], label=f"{label_b} val_loss")

    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=200)
    plt.close()


def _save_confusion_matrix(y_true, y_pred, classes, out_png, title):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)

    plt.figure(figsize=(10, 8))
    disp.plot(
        include_values=False,  # 类别多时更清晰
        xticks_rotation=45,
        cmap=None,
        colorbar=True,
    )
    plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=220)
    plt.close()



def set_seed(seed: int = 42) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model: torch.nn.Module, base_lr: float, weight_decay: float):
    """
    ViT 使用差分学习率：
    - backbone（除 heads 外）用更小 lr：避免破坏预训练表示
    - heads 用更大 lr：让新分类头更快适配数据集
    """
    head_params = []
    backbone_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("heads."):
            head_params.append(p)
        else:
            backbone_params.append(p)

    # head_lr = 5 * backbone_lr
    param_groups = [
        {"params": backbone_params, "lr": base_lr},
        {"params": head_params, "lr": base_lr * 5.0},
    ]

    return optim.AdamW(param_groups, weight_decay=weight_decay)


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = (device.type == "cuda")
    set_seed(42)

    # 超参区 
    backbone = "vit_b_16"
    batch_size = 32
    epochs = 30
    # 预训练微调时，backbone 的 lr 一般要比从零训练更小
    base_lr = 1e-4
    weight_decay = 0.03
    label_smoothing = 0.1
    # 迁移学习：启用 ImageNet 预训练权重
    use_pretrained = True
    # 分阶段：先只训 head 再全网微调
    warmup_epochs = 2
	#数据加载
    train_loader, val_loader, _, classes = get_dataloaders("./data", batch_size=batch_size)
    num_classes = len(classes)
    print(f"Detected {num_classes} classes | device={device} | backbone={backbone}")
	#模型加载
    # warmup 阶段先只训练分类头
    model = get_vit_transfer(
        num_classes=num_classes,
        backbone=backbone,
        fine_tune=False,          # warmup 阶段只训练 heads
        use_pretrained=use_pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    # 混合精度
    use_amp = (device.type == "cuda")
    scaler = GradScaler(device.type, enabled=use_amp)

    best_f1 = 0.0
    best_epoch = -1
    best_state = None
    history_rows = []

    print("Start Training ViT (pretrained + staged finetune)...")

    # 先用 head-only 热身，稳定收敛
    optimizer = build_optimizer(model, base_lr=base_lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    for epoch in range(epochs):
        # warmup 结束后，解冻 backbone 进入全网微调
        if epoch == warmup_epochs:
            print(f"Unfreeze backbone at epoch {epoch+1} -> full fine-tune")

            # 解冻全网参数
            for p in model.parameters():
                p.requires_grad = True

            # 重新构建 optimizer，让差分学习率分组生效
            optimizer = build_optimizer(model, base_lr=base_lr, weight_decay=weight_decay)

            # 重新初始化 scheduler，使 T_max 与剩余 epoch 对齐
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - epoch, eta_min=1e-6)

        # train
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type=device.type, enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())

        # val
        model.eval()
        val_preds, val_targets = [], []
        val_loss = 0.0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                with autocast(device_type=device.type, enabled=use_amp):
                    logits = model(inputs)
                    loss = criterion(logits, labels)
                val_loss += float(loss.item())

                preds = logits.argmax(dim=1)
                val_preds.extend(preds.cpu().tolist())
                val_targets.extend(labels.cpu().tolist())

        val_acc = (sum(p == t for p, t in zip(val_preds, val_targets)) / len(val_targets)) * 100.0
        val_f1 = float(f1_score(val_targets, val_preds, average="macro")) * 100.0
        avg_val_loss = val_loss / len(val_loader)

        scheduler.step()

        # 打印 backbone/head 的 lr，方便观察学习率变化
        lrs = [pg["lr"] for pg in optimizer.param_groups]
        avg_train_loss = running_loss / len(train_loader)
        print(
            f"Epoch {epoch+1:03d} | "
            f"Loss {avg_train_loss:.4f} | "
            f"Val Loss {avg_val_loss:.4f} | "
            f"Val Acc {val_acc:.2f}% | "
            f"Val F1(macro) {val_f1:.2f}% | "
            f"LR(backbone/head) {lrs[0]:.2e}/{lrs[1]:.2e}"
        )
        history_rows.append({
            "epoch": epoch+1,
            "train_loss": float(avg_train_loss),
            "val_loss": float(avg_val_loss),
            "val_acc": float(val_acc),
            "val_f1": float(val_f1),
            "lr_backbone": float(lrs[0]),
            "lr_head": float(lrs[1]),
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    
    # 训练曲线与混淆矩阵
    plot_dir = os.path.join("checkpoints", "plots")
    hist_path = os.path.join("checkpoints", "history_vit.csv")
    _save_history_csv(
        hist_path,
        fieldnames=["epoch", "train_loss", "val_loss", "val_acc", "val_f1", "lr_backbone", "lr_head"],
        rows=history_rows,
    )
    _plot_loss_curve(
        history_rows,
        out_png=os.path.join(plot_dir, "loss_vit.png"),
        title=f"ViT Loss Curve ({backbone})",
    )

    # best_state 生成混淆矩阵
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
        model.eval()
        cm_preds, cm_targets = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                with autocast(device_type=device.type, enabled=use_amp):
                    logits = model(inputs)
                preds = logits.argmax(dim=1).cpu().tolist()
                cm_preds.extend(preds)
                cm_targets.extend(labels.tolist())
        _save_confusion_matrix(
            cm_targets,
            cm_preds,
            classes,
            out_png=os.path.join(plot_dir, "cm_vit.png"),
            title=f"ViT Confusion Matrix (Val) ({backbone})",
        )

# 保存 
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = os.path.join("checkpoints", f"{backbone}_best.pth")

    torch.save(
        {
            "model": best_state if best_state is not None else model.state_dict(),
            "backbone": backbone,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "classes": classes,
            "hparams": {
                "batch_size": batch_size,
                "epochs": epochs,
                "base_lr": base_lr,
                "weight_decay": weight_decay,
                "label_smoothing": label_smoothing,
                "use_pretrained": use_pretrained,
                "warmup_epochs": warmup_epochs,
            },
        },
        ckpt_path,
    )

    with open(os.path.join("checkpoints", "classes.json"), "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False)

    print(f"Best Val F1(macro): {best_f1:.2f}% at epoch {best_epoch}")
    print(f"Saved: {ckpt_path}")


if __name__ == "__main__":
    train()
