import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import f1_score

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 为了复现性，牺牲一点点速度
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    correct = (preds == targets).sum().item()
    return correct / targets.size(0)

# --- Mixup 相关函数 ---
def mixup_data(x, y, alpha=0.4, use_cuda=True):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    device = x.device
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
# --------------------

def train_one_epoch(model: nn.Module,
                    loader: DataLoader,
                    criterion: nn.Module,
                    optimizer: Optimizer,
                    device: torch.device,
                    use_mixup: bool = True) -> Tuple[float, float]:
    """
    单个 epoch 的训练：支持 Mixup
    """
    model.train()
    running_loss = 0.0
    running_acc = 0.0

    for images, targets in tqdm(loader, desc="train", leave=False):
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        # 50% 概率或者全程启用 Mixup，这里设为全程启用但 Alpha 设为 0.4 (较温和)
        # 只有在训练集样本 > 1 类时才能 mixup
        if use_mixup and images.size(0) > 1:
            images, targets_a, targets_b, lam = mixup_data(images, targets, alpha=0.4)
            outputs = model(images)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            
            # Mixup 下的准确率计算比较模糊，这里近似计算
            # 实际上 Mixup 训练时 Training Acc 会偏低，这是正常的
            _, predicted = torch.max(outputs.data, 1)
            acc = (lam * (predicted == targets_a).sum().float() + 
                   (1 - lam) * (predicted == targets_b).sum().float()) / images.size(0)
            running_acc += acc.item() * images.size(0)
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            running_acc += accuracy_from_logits(outputs, targets) * images.size(0)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    dataset_size = len(loader.dataset)
    return running_loss / dataset_size, running_acc / dataset_size

def evaluate(model: nn.Module,
             loader: DataLoader,
             criterion: nn.Module,
             device: torch.device) -> Tuple[float, float, float]:
    """
    验证/测试：返回 (val_loss, val_acc, val_macro_f1)
    """
    model.eval()
    running_loss = 0.0
    running_acc = 0.0

    all_targets = []
    all_preds = []

    with torch.no_grad():
        for images, targets in tqdm(loader, desc="val", leave=False):
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)
            running_acc += accuracy_from_logits(outputs, targets) * images.size(0)

            preds = torch.argmax(outputs, dim=1)
            all_targets.extend(targets.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())

    dataset_size = len(loader.dataset)
    avg_loss = running_loss / dataset_size
    avg_acc = running_acc / dataset_size

    if len(all_targets) > 0:
        macro_f1 = f1_score(all_targets, all_preds, average="macro")
    else:
        macro_f1 = 0.0

    return avg_loss, avg_acc, macro_f1

def save_checkpoint(model: nn.Module,
                    class_to_idx: Dict[str, int],
                    output_dir: Path,
                    filename: str = "model.pth") -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / filename
    torch.save({
        "model_state": model.state_dict(),
        "class_to_idx": class_to_idx,
    }, model_path)

    mapping_path = output_dir / "class_to_idx.json"
    with mapping_path.open("w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, indent=2)

    return model_path

def save_metrics(metrics: Dict[str, float], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)