import os
import json
import csv

import torch
import torch.nn as nn
import torch.optim as optim

from models.basic_cnn import get_my_cnn
from dataset import get_dataloaders


# 画图依赖
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def save_history_csv(path, rows):
	os.makedirs(os.path.dirname(path), exist_ok=True)
	with open(path, "w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(
			f,
			fieldnames=["epoch", "lr", "train_loss", "val_loss", "val_acc"],
		)
		writer.writeheader()
		writer.writerows(rows)


def plot_loss_curve(history_rows, out_png, title):
	epochs = [r["epoch"] for r in history_rows]
	train_loss = [r["train_loss"] for r in history_rows]
	val_loss = [r["val_loss"] for r in history_rows]

	plt.figure()
	plt.plot(epochs, train_loss, label="train_loss")
	plt.plot(epochs, val_loss, label="val_loss")
	plt.xlabel("epoch")
	plt.ylabel("loss")
	plt.title(title)
	plt.legend()
	plt.tight_layout()

	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	plt.savefig(out_png, dpi=200)
	plt.close()


def plot_loss_compare(csv_a, csv_b, out_png, title, label_a="BasicCNN", label_b="ResNet"):
	def _read(csv_path):
		rows = []
		with open(csv_path, "r", encoding="utf-8") as f:
			reader = csv.DictReader(f)
			for r in reader:
				rows.append({
					"epoch": int(r["epoch"]),
					"train_loss": float(r["train_loss"]),
					"val_loss": float(r["val_loss"]),
				})
		return rows

	ha = _read(csv_a)
	hb = _read(csv_b)

	plt.figure()
	plt.plot([r["epoch"] for r in ha], [r["train_loss"] for r in ha], label=f"{label_a} train_loss")
	plt.plot([r["epoch"] for r in hb], [r["train_loss"] for r in hb], label=f"{label_b} train_loss")
	plt.plot([r["epoch"] for r in ha], [r["val_loss"] for r in ha], label=f"{label_a} val_loss")
	plt.plot([r["epoch"] for r in hb], [r["val_loss"] for r in hb], label=f"{label_b} val_loss")

	plt.xlabel("epoch")
	plt.ylabel("loss")
	plt.title(title)
	plt.legend()
	plt.tight_layout()

	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	plt.savefig(out_png, dpi=200)
	plt.close()


def save_confusion_matrix(y_true, y_pred, classes, out_png, title):
	cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
	disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)

	plt.figure(figsize=(10, 8))
	disp.plot(
		include_values=False,   # 类别多时更清晰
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

	train_loader, val_loader, _, classes = get_dataloaders("./data", batch_size=64)
	num_classes = len(classes)
	print(f"检测到 {num_classes} 个类别，使用设备: {device}")

	epochs = 50
	patience = 10  # 早停：连续 patience 个 epoch 无提升则停止
	model = get_my_cnn(num_classes).to(device)

	criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
	optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-2)
	scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

	best_acc = 0.0
	epochs_no_improve = 0

	save_dir = "checkpoints"
	os.makedirs(save_dir, exist_ok=True)

	best_save_path = os.path.join(save_dir, "best_basic_cnn.pth")
	last_save_path = os.path.join(save_dir, "last_basic_cnn.pth")

	# 记录训练过程，用于画 loss 曲线
	history_rows = []

	print("Start Training ...")

	for epoch in range(epochs):
		# ---- train ----
		model.train()
		running_loss = 0.0

		for inputs, labels in train_loader:
			inputs, labels = inputs.to(device), labels.to(device)

			optimizer.zero_grad()
			outputs = model(inputs)
			loss = criterion(outputs, labels)

			loss.backward()
			optimizer.step()

			running_loss += loss.item()

		scheduler.step()
		current_lr = optimizer.param_groups[0]["lr"]

		avg_train_loss = running_loss / len(train_loader)

		# ---- val ----
		model.eval()
		val_correct = 0
		val_total = 0
		val_loss_sum = 0.0

		val_targets = []
		val_preds = []

		with torch.no_grad():
			for inputs, labels in val_loader:
				inputs, labels = inputs.to(device), labels.to(device)

				outputs = model(inputs)
				loss = criterion(outputs, labels)
				val_loss_sum += loss.item()

				predicted = outputs.argmax(dim=1)

				val_total += labels.size(0)
				val_correct += (predicted == labels).sum().item()

				val_targets.extend(labels.cpu().tolist())
				val_preds.extend(predicted.cpu().tolist())

		val_acc = 100.0 * val_correct / val_total
		avg_val_loss = val_loss_sum / len(val_loader)

		print(
			f"Epoch {epoch+1}/{epochs} | "
			f"LR: {current_lr:.5f} | "
			f"Loss: {avg_train_loss:.4f} | "
			f"Val Loss: {avg_val_loss:.4f} | "
			f"Val Acc: {val_acc:.2f}%"
		)

		history_rows.append({
			"epoch": epoch + 1,
			"lr": float(current_lr),
			"train_loss": float(avg_train_loss),
			"val_loss": float(avg_val_loss),
			"val_acc": float(val_acc),
		})

		# ---- best + early stopping ----
		if val_acc > best_acc:
			best_acc = val_acc
			epochs_no_improve = 0
			torch.save(model.state_dict(), best_save_path)
			print(f" New Best Acc: {best_acc:.2f}% -> saved: {best_save_path}")
		else:
			epochs_no_improve += 1
			print(f"  - No improvement for {epochs_no_improve} epochs.")

		if epochs_no_improve >= patience:
			print(f"\n[Early Stopping] 验证集准确率连续 {patience} 个 Epoch 未提升，停止训练。")
			print(f"最佳准确率: {best_acc:.2f}%")
			break

	# 保存 last 模型
	torch.save(model.state_dict(), last_save_path)
	print(f"Last Epoch Model saved to {last_save_path}")

	# 保存 classes 映射
	class_path = os.path.join(save_dir, "classes.json")
	with open(class_path, "w", encoding="utf-8") as f:
		json.dump(classes, f, ensure_ascii=False)

	# 画图 & 导出记录
	plot_dir = os.path.join(save_dir, "plots")
	hist_path = os.path.join(save_dir, "history_basic_cnn.csv")

	save_history_csv(hist_path, history_rows)
	plot_loss_curve(
		history_rows,
		out_png=os.path.join(plot_dir, "loss_basic_cnn.png"),
		title="BasicCNN Loss Curve",
	)

	# 混淆矩阵：用 best 权重重新跑一遍 val
	if os.path.exists(best_save_path):
		model.load_state_dict(torch.load(best_save_path, map_location=device), strict=True)
		model.eval()

		cm_targets = []
		cm_preds = []

		with torch.no_grad():
			for inputs, labels in val_loader:
				inputs = inputs.to(device)
				outputs = model(inputs)
				preds = outputs.argmax(dim=1).cpu().tolist()
				cm_preds.extend(preds)
				cm_targets.extend(labels.tolist())

		save_confusion_matrix(
			cm_targets,
			cm_preds,
			classes,
			out_png=os.path.join(plot_dir, "cm_basic_cnn.png"),
			title="BasicCNN Confusion Matrix (Val)",
		)

	# 如果 ResNet 的 history 已存在，生成对比图（BasicCNN vs ResNet）
	resnet_hist = os.path.join(save_dir, "history_resnet.csv")
	if os.path.exists(resnet_hist):
		plot_loss_compare(
			csv_a=hist_path,
			csv_b=resnet_hist,
			out_png=os.path.join(plot_dir, "loss_compare_basiccnn_resnet.png"),
			title="Loss Curve Comparison: BasicCNN vs ResNet",
			label_a="BasicCNN",
			label_b="ResNet",
		)


if __name__ == "__main__":
	train()
