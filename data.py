from pathlib import Path
from typing import Tuple, List

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from PIL import Image


def build_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    构建训练 / 验证用的 transforms

    训练增强适度加强：
    - RandomResizedCrop scale=(0.6, 1.0)
    - 随机水平翻转
    - 随机旋转 20°
    - 颜色抖动
    - RandomErasing
    """
    train_transform = transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)), # 植物主体通常较大，稍微保守一点
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(), # 新增：植物很多是俯拍，垂直翻转有效
        transforms.RandomRotation(30),   # 角度可以稍微大一点
        transforms.ColorJitter(
            brightness=0.3, # 光照变化大
            contrast=0.3,   # 对比度变化大
            saturation=0.2,
            hue=0.02        # 减小色相抖动，防止改变植物真实颜色
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.2)),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, eval_transform


def _split_indices(length: int, val_split: float, seed: int):
    """
    简单划分 train/val 的索引

    在将来你可以替换为 KFold / StratifiedKFold
    """
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(length, generator=generator).tolist()
    val_size = max(1, int(length * val_split))
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    return train_indices, val_indices


def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    val_split: float = 0.2,
    seed: int = 42,
    image_size: int = 256,
):
    """
    创建 train / val 的 DataLoader
    """
    data_dir = Path(data_dir)
    train_dir = data_dir / "train"

    train_transform, eval_transform = build_transforms(image_size)

    full_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    class_names = full_dataset.classes
    print(f"Found {len(full_dataset)} training images, {len(class_names)} classes.")

    train_indices, val_indices = _split_indices(len(full_dataset), val_split, seed)

    train_dataset = Subset(full_dataset, train_indices)

    # 验证集用 eval_transform
    val_dataset_base = datasets.ImageFolder(train_dir, transform=eval_transform)
    val_dataset = Subset(val_dataset_base, val_indices)

    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=num_workers,
                              pin_memory=True)

    val_loader = DataLoader(val_dataset,
                            batch_size=batch_size,
                            shuffle=False,
                            num_workers=num_workers,
                            pin_memory=True)

    return train_loader, val_loader, class_names


def create_test_loader(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 256,
) -> DataLoader:
    """
    为 test/ 目录创建一个 DataLoader（无 label）
    """
    data_dir = Path(data_dir)
    test_dir = data_dir / "test"

    _, eval_transform = build_transforms(image_size)

    class UnlabeledImageDataset(Dataset):
        def __init__(self, root: Path, transform, return_path: bool = False):
            self.root = Path(root)
            self.transform = transform
            self.return_path = return_path
            self.paths: List[Path] = sorted(
                [p for p in self.root.glob("*.png")] +
                [p for p in self.root.glob("*.jpg")] +
                [p for p in self.root.glob("*.jpeg")]
            )

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, index: int):
            image_path = self.paths[index]
            image = Image.open(image_path).convert("RGB")
            transformed_image = self.transform(image)
            if self.return_path:
                return transformed_image, str(image_path)
            return transformed_image

    test_dataset = UnlabeledImageDataset(test_dir, eval_transform, return_path=False)
    test_loader = DataLoader(test_dataset,
                             batch_size=batch_size,
                             shuffle=False,
                             num_workers=num_workers,
                             pin_memory=True)
    return test_loader
