import os
import json  # 必须引入
import csv

import torch
import torch.nn as nn
import torch.optim as optim

from models.resnet_transfer import get_resnet_transfer
from dataset import get_dataloaders

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def _save_history_csv(path, fieldnames, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_loss_curve(history_rows, out_png, title):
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


def train():
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	if device.type == 'cuda':
		# 让 cudnn 自动寻找更快的卷积算法
		torch.backends.cudnn.benchmark = True
	

	# # 可调参数，通过微调最后选择了参数值如下
	backbone = 'resnet50'  # 显存不够就减 batch_size
	unfreeze_layers = ('layer4',)  # 可取('layer3', 'layer4')
	batch_size = 32
	epochs = 40
	lr_backbone = 1e-4
	lr_head = 1e-3
	weight_decay = 1e-4
	label_smoothing = 0.1

	train_loader, val_loader, _, classes = get_dataloaders('./data', batch_size=batch_size)
	num_classes = len(classes)
	print(f"检测到 {num_classes} 个类别，使用设备: {device}")

	model = get_resnet_transfer(
		num_classes,
		fine_tune=True,
		backbone=backbone,
		unfreeze_layers=unfreeze_layers,
	).to(device)
	
	criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
	
	# 优化器
	backbone_params = []
	for layer_name in unfreeze_layers:
		if hasattr(model, layer_name):
			backbone_params += list(getattr(model, layer_name).parameters())
		else:
			raise AttributeError(f"Model has no attribute: {layer_name}")

	optimizer = optim.AdamW(
		[
			{'params': backbone_params, 'lr': lr_backbone},  # 卷积层学习率低一点
			{'params': model.fc.parameters(), 'lr': lr_head},  # 分类头学习率正常
		],
		weight_decay=weight_decay,
	)

	# 学习率调度：Cosine 通常比固定 lr 更容易突破瓶颈
	scheduler = optim.lr_scheduler.CosineAnnealingLR(
		optimizer,
		T_max=epochs,
		eta_min=1e-6,
	)

	# 混合精度：更快、更省显存
	use_amp = (device.type == 'cuda')
	scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

	print(f"Start Training ResNet (Fine-Tuning) | backbone={backbone} | epochs={epochs} | bs={batch_size}...")
	
	best_acc = 0.0
	best_state = None
	history_rows = []
	
	for epoch in range(epochs):
		model.train()
		running_loss = 0.0
		train_correct = 0
		train_total = 0
		
		for inputs, labels in train_loader:
			inputs, labels = inputs.to(device), labels.to(device)
			
			optimizer.zero_grad()
			with torch.cuda.amp.autocast(enabled=use_amp):
				outputs = model(inputs)
				loss = criterion(outputs, labels)
			scaler.scale(loss).backward()
			scaler.step(optimizer)
			scaler.update()
			
			running_loss += loss.item()
			_, predicted = torch.max(outputs.data, 1)
			train_total += labels.size(0)
			train_correct += (predicted == labels).sum().item()

		train_acc = 100 * train_correct / max(1, train_total)
		
		# 验证环节
		model.eval()
		val_correct = 0
		val_total = 0
		val_loss = 0.0
		val_preds = []
		val_targets = []

		with torch.no_grad():
			for inputs, labels in val_loader:
				inputs, labels = inputs.to(device), labels.to(device)
				with torch.cuda.amp.autocast(enabled=use_amp):
					outputs = model(inputs)
					loss = criterion(outputs, labels)
				val_loss += loss.item()

				_, predicted = torch.max(outputs.data, 1)
				val_total += labels.size(0)
				val_correct += (predicted == labels).sum().item()

				val_preds.extend(predicted.cpu().tolist())
				val_targets.extend(labels.cpu().tolist())

		val_acc = 100 * val_correct / val_total
		avg_val_loss = val_loss / len(val_loader)
		scheduler.step()
		current_lrs = [pg['lr'] for pg in optimizer.param_groups]
		avg_train_loss = running_loss / len(train_loader)
		print(
			f"Epoch {epoch+1:03d} | "
			f"Loss: {avg_train_loss:.4f} | "
			f"Val Loss: {avg_val_loss:.4f} | "
			f"Train Acc: {train_acc:.2f}% | "
			f"Val Acc: {val_acc:.2f}% | "
			f"LR(backbone/head): {current_lrs[0]:.2e}/{current_lrs[1]:.2e}"
		)
		history_rows.append({"epoch": epoch+1, "train_loss": float(avg_train_loss), "val_loss": float(avg_val_loss), "train_acc": float(train_acc), "val_acc": float(val_acc)})
		
		# 只保存最好的模型
		if val_acc > best_acc:
			best_acc = val_acc
			best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

	#保存模型和类别
	save_dir = 'checkpoints'
	if not os.path.exists(save_dir):
		os.makedirs(save_dir)

	#  保存 best 权重
	save_path = os.path.join(save_dir, f'{backbone}_best.pth')
	if best_state is None:
		best_state = model.state_dict()
	torch.save(best_state, save_path)
	
	# 保存类别映射，解决预测错位问题
	class_path = os.path.join(save_dir, 'classes.json')
	with open(class_path, 'w') as f:
		json.dump(classes, f)
		
	
	# 训练曲线与混淆矩阵
	plot_dir = os.path.join("checkpoints", "plots")
	hist_path = os.path.join("checkpoints", "history_resnet.csv")
	_save_history_csv(
		hist_path,
		fieldnames=["epoch", "train_loss", "val_loss", "train_acc", "val_acc"],
		rows=history_rows,
	)
	_plot_loss_curve(
		history_rows,
		out_png=os.path.join(plot_dir, "loss_resnet.png"),
		title=f"ResNet Loss Curve ({backbone})",
	)

	# 用 best_state 重新跑一遍 val，生成混淆矩阵
	if best_state is not None:
		model.load_state_dict(best_state, strict=True)
		model.eval()
		cm_preds, cm_targets = [], []
		with torch.no_grad():
			for inputs, labels in val_loader:
				inputs = inputs.to(device)
				with torch.cuda.amp.autocast(enabled=use_amp):
					outputs = model(inputs)
				preds = outputs.argmax(dim=1).cpu().tolist()
				cm_preds.extend(preds)
				cm_targets.extend(labels.tolist())
		_save_confusion_matrix(
			cm_targets,
			cm_preds,
			classes,
			out_png=os.path.join(plot_dir, "cm_resnet.png"),
			title=f"ResNet Confusion Matrix (Val) ({backbone})",
		)

	# 若 BasicCNN history 已存在，则画对比图
	basic_hist = os.path.join("checkpoints", "history_basic_cnn.csv")
	if os.path.exists(basic_hist):
		_plot_loss_compare(
			csv_a=basic_hist,
			csv_b=hist_path,
			out_png=os.path.join(plot_dir, "loss_compare_basiccnn_resnet.png"),
			title="Loss Curve Comparison: BasicCNN vs ResNet",
			label_a="BasicCNN",
			label_b="ResNet",
		)

	print(f"Best Val Acc: {best_acc:.2f}%")
	print(f"Model saved to {save_path}")
	print(f"Classes saved to {class_path}")

if __name__ == '__main__':
	train()