import os
import argparse
import json
import random
from typing import List, Tuple, Optional

import torch
from torch.amp import autocast
from PIL import Image

from dataset import data_transforms

# 三种模型的构建函数
from models.basic_cnn import get_my_cnn           # train.py 用的 :contentReference[oaicite:5]{index=5}
from models.resnet_transfer import get_resnet_transfer  # train_resnet.py 用的 :contentReference[oaicite:6]{index=6}
from models.vit_transfer import get_vit_transfer        # train_vit.py 用的 


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_random_image_from_train(train_root: str, seed: Optional[int] = None):
    """
    从 ./data/train 下随机挑：
    1) 一个类别文件夹
    2) 该类别中的一张随机图片
    返回：(img_path, true_class_name)
    """
    if not os.path.isdir(train_root):
        raise FileNotFoundError(f"train folder not found: {train_root}")

    class_dirs = [
        d for d in os.listdir(train_root)
        if os.path.isdir(os.path.join(train_root, d))
    ]
    if not class_dirs:
        raise RuntimeError(f"No class folders found under: {train_root}")

    rng = random.Random(seed) if seed is not None else random

    true_class = rng.choice(class_dirs)
    class_path = os.path.join(train_root, true_class)

    imgs = [
        os.path.join(class_path, f)
        for f in os.listdir(class_path)
        if f.lower().endswith(IMG_EXTS)
    ]
    if not imgs:
        raise RuntimeError(f"No images found in class folder: {class_path}")

    img_path = rng.choice(imgs)
    return img_path, true_class


def load_classes(ckpt_dir: str) -> List[str]:
    """
    三种模型都依赖同一份 classes.json
    """
    path = os.path.join(ckpt_dir, "classes.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"classes.json not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_default_ckpt_path(model_name: str) -> str:
    """
    给三种模型提供默认 ckpt 路径
    """
    if model_name == "basic":
        return os.path.join("checkpoints", "best_basic_cnn.pth")     # train.py :contentReference[oaicite:11]{index=11}
    if model_name == "resnet":
        return os.path.join("checkpoints", "resnet50_best.pth")      # train_resnet.py :contentReference[oaicite:12]{index=12}
    if model_name == "vit":
        return os.path.join("checkpoints", "vit_b_16_best.pth")      # train_vit.py :contentReference[oaicite:13]{index=13}
    raise ValueError(f"Unknown model_name: {model_name}")


def build_and_load_model(model_name: str, ckpt_path: str, classes: List[str], device: torch.device):
    """
    统一构建 + 加载权重：
    - basic/resnet：ckpt 是 state_dict
    - vit：ckpt 是 dict，取 ckpt["model"]
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    num_classes = len(classes)

    if model_name == "basic":
        model = get_my_cnn(num_classes).to(device)  # train.py :contentReference[oaicite:14]{index=14}
        state_dict = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model

    if model_name == "resnet":
        # 训练脚本默认 backbone='resnet50' 且 unfreeze=('layer4',) :contentReference[oaicite:15]{index=15}
        # 推理阶段只要结构一致即可
        model = get_resnet_transfer(
            num_classes=num_classes,
            fine_tune=True,
            backbone="resnet50",
            unfreeze_layers=("layer4",),
        ).to(device)
        state_dict = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model

    if model_name == "vit":
        ckpt = torch.load(ckpt_path, map_location=device)
        if not (isinstance(ckpt, dict) and "model" in ckpt):
            raise RuntimeError("ViT checkpoint format unexpected: expect dict with key 'model'")

        backbone = ckpt.get("backbone", "vit_b_16")  # train_vit.py 保存了 backbone :contentReference[oaicite:16]{index=16}
        state_dict = ckpt["model"]

        model = get_vit_transfer(
            num_classes=num_classes,
            backbone=backbone,
            fine_tune=True,
            use_pretrained=False,
        ).to(device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model

    raise ValueError(f"Unknown model_name: {model_name}")


@torch.no_grad()
def predict_one_image(
    model,
    img_path: str,
    classes: List[str],
    device: torch.device,
    topk: int = 5,
    use_amp: bool = True,
) -> List[Tuple[str, float]]:
    """
    单张图片预测，返回 TopK: [(class_name, prob), ...]
    统一使用 dataset.py 的 val transform :contentReference[oaicite:17]{index=17}
    """
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    img = Image.open(img_path).convert("RGB")
    x = data_transforms["val"](img).unsqueeze(0).to(device)

    amp_on = (use_amp and device.type == "cuda")
    with autocast(device_type=device.type, enabled=amp_on):
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]

    k = min(topk, probs.numel())
    values, indices = torch.topk(probs, k=k)
    return [(classes[i], float(v)) for v, i in zip(values.tolist(), indices.tolist())]


def maybe_show_image(img_path: str, model_name: str, true_class: str, results: List[Tuple[str, float]]):

    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[Warn] matplotlib not available, skip show. err={e}")
        return

    img = Image.open(img_path).convert("RGB")
    pred_class, pred_prob = results[0]
    ok = (pred_class == true_class)

    title_lines = [
        f"Model: {model_name}",
        f"Pred : {pred_class} ({pred_prob:.4f})",
        f"True : {true_class}",
        f"Match: {ok}",
        "TopK:"
    ]
    for name, prob in results[:5]:
        title_lines.append(f"  {name}: {prob:.4f}")

    plt.figure()
    plt.imshow(img)
    plt.axis("off")
    plt.title("\n".join(title_lines))
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Demo: random train image -> predict -> compare GT (3 models)")
    parser.add_argument("--model", type=str, required=True,
                        choices=["basic", "resnet", "vit"],
                        help="choose model: basic | resnet | vit")
    parser.add_argument("--data_dir", type=str, default="./data", help="data root containing train/test")
    parser.add_argument("--ckpt", type=str, default="", help="checkpoint path (optional)")
    parser.add_argument("--topk", type=int, default=5, help="Top-K predictions to print")
    parser.add_argument("--cpu", action="store_true", help="force CPU")
    parser.add_argument("--show", action="store_true", help="show image window")
    parser.add_argument("--seed", type=int, default=42, help="seed for reproducible random demo")
    parser.add_argument("--repeat", type=int, default=1, help="repeat demo N times")
    parser.add_argument("--no_amp", action="store_true", help="disable autocast AMP")

    args = parser.parse_args()
    set_seed(args.seed)

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    ckpt_path = args.ckpt.strip() if args.ckpt.strip() else get_default_ckpt_path(args.model)
    ckpt_dir = os.path.dirname(ckpt_path) if os.path.dirname(ckpt_path) else "checkpoints"

    classes = load_classes(ckpt_dir)
    model = build_and_load_model(args.model, ckpt_path, classes, device)

    train_root = os.path.join(args.data_dir, "train")

    correct = 0
    total = 0

    for i in range(args.repeat):
        img_path, true_class = pick_random_image_from_train(train_root, seed=args.seed + i)

        results = predict_one_image(
            model=model,
            img_path=img_path,
            classes=classes,
            device=device,
            topk=args.topk,
            use_amp=(not args.no_amp),
        )

        pred_class, pred_prob = results[0]
        ok = (pred_class == true_class)

        total += 1
        correct += int(ok)

        print("\n========== DEMO ==========")
        print(f"Model: {args.model}")
        print(f"[{i+1}/{args.repeat}] Image: {img_path}")
        print(f"True : {true_class}")
        print(f"Pred : {pred_class}  prob={pred_prob:.6f}")
        print(f"Match: {ok}")
        print("\nTopK:")
        for rank, (name, prob) in enumerate(results, start=1):
            mark = " <-- TRUE" if name == true_class else ""
            print(f"{rank:02d}. {name:<25s} {prob:.6f}{mark}")
        print("==========================\n")

        if args.show:
            maybe_show_image(img_path, args.model, true_class, results)

    if args.repeat > 1:
        acc = correct / total * 100.0
        print(f"Summary: {correct}/{total} correct  ({acc:.2f}%)")


if __name__ == "__main__":
    main()
