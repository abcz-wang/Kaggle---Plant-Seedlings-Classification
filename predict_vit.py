import os
import json
import csv

import torch
from torch.amp import autocast
from torch.utils.data import DataLoader

from dataset import KaggleTestDataset, data_transforms
from models.vit_transfer import get_vit_transfer


def predict():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    backbone = "vit_b_16"
    batch_size = 32
    ckpt_path = os.path.join("checkpoints", f"{backbone}_best.pth")

    # 加载 checkpoint
    if not os.path.exists(ckpt_path):
        print(f"Error: checkpoint not found: {ckpt_path}")
        return

    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) else ckpt

    #  加载类别映射
    if isinstance(ckpt, dict) and "classes" in ckpt:
        classes = ckpt["classes"]
    else:
        with open(os.path.join("checkpoints", "classes.json"), "r", encoding="utf-8") as f:
            classes = json.load(f)

    num_classes = len(classes)
    print(f"Loaded {num_classes} classes")

    #  构建模型 
    model = get_vit_transfer(
        num_classes=num_classes,
        backbone=backbone,
        fine_tune=True,
        use_pretrained=False,   # 推理只需要加载 ckpt 权重即可
    ).to(device)

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    #  构建 test_loader
    test_dataset = KaggleTestDataset(
        root_dir="./data/test",
        transform=data_transforms["val"]
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0  
    )

    use_amp = (device.type == "cuda")

    # 推理并生成 submission
    out_path = "submission_vit.csv"
    print("Start predicting...")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "species"])

        with torch.no_grad():
            for images, filenames in test_loader:
                images = images.to(device)

                with autocast(device_type=device.type, enabled=use_amp):
                    logits = model(images)

                preds = logits.argmax(dim=1).cpu().tolist()

                for name, p in zip(filenames, preds):
                    writer.writerow([name, classes[p]])

    print(f"Submission saved to: {out_path}")


if __name__ == "__main__":
    predict()
