import torch
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torchvision import transforms, datasets
from torchvision.transforms import InterpolationMode
import os
from PIL import Image

data_transforms = {
    'train': transforms.Compose([
        # 使用 RandomResizedCrop 能减少纯 Resize 带来的形变，同时引入尺度增强
        transforms.RandomResizedCrop(
            224,
            scale=(0.7, 1.0),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
    ]),
    'val': transforms.Compose([
        # 验证/测试
        transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

# 自定义测试集 Dataset
class KaggleTestDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = sorted(os.listdir(root_dir))  # 排序，保证顺序一致

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.root_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, img_name  # 返回图片和文件名

def get_dataloaders(data_dir, batch_size=32, val_split=0.2):
    # 数据目录
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')
    full_dataset = datasets.ImageFolder(train_dir)
    classes = full_dataset.classes
    
    # 计算切分数量
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    
    # 生成随机切分的索引
    train_subset_indices, val_subset_indices = random_split(
        full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    # 创建两个带不同 Transform 的数据集
    train_data_with_aug = datasets.ImageFolder(train_dir, transform=data_transforms['train'])
    val_data_clean = datasets.ImageFolder(train_dir, transform=data_transforms['val'])

    # 训练集：使用带增强的数据集 + 训练索引
    train_dataset = Subset(train_data_with_aug, train_subset_indices.indices)
    # 验证集：使用干净的数据集 + 验证索引
    val_dataset = Subset(val_data_clean, val_subset_indices.indices)

    num_workers = 0 
    
    # 创建 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False, # num_workers=0 时必须为 False
    )
    
    # 验证集不需要 shuffle
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
    )

    # 测试集加载
    test_dataset = KaggleTestDataset(test_dir, data_transforms['val'])
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
    )
    
    return train_loader, val_loader, test_loader, classes