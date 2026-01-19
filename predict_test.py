import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from torch.nn import functional as F
from tqdm import tqdm

from Task2.data import build_transforms
from model import create_model


def load_checkpoint(checkpoint_path: Path, device: torch.device, model_name: str) -> Tuple[torch.nn.Module, List[str]]:
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_to_idx = checkpoint["class_to_idx"]
    idx_to_class = [cls for cls, _ in sorted(class_to_idx.items(), key=lambda x: x[1])]

    # 注意：这里需要知道训练时用的是什么模型架构，默认尝试从 args 获取，或者你可以手动指定
    model = create_model(num_classes=len(idx_to_class), pretrained=False, model_name=model_name)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, idx_to_class


def predict_test_set_tta(test_dir: Path,
                         model: torch.nn.Module,
                         device: torch.device,
                         image_size: int,
                         idx_to_class: List[str]) -> List[Tuple[str, str]]:
    """
    使用 TTA (Test Time Augmentation) 进行预测
    策略：原图 + 水平翻转，概率取平均
    """
    _, eval_transform = build_transforms(image_size)
    image_paths = sorted([p for p in test_dir.glob("*.png")])
    
    results = []
    
    for image_path in tqdm(image_paths, desc="Predicting (TTA)"):
        image = Image.open(image_path).convert("RGB")
        
        # 1. 基础预处理
        img_tensor = eval_transform(image).unsqueeze(0).to(device) # [1, 3, H, W]
        
        # 2. 生成翻转版本 (Horizontal Flip)
        # dims=3 是宽度维度 (Batch, Channel, Height, Width)
        img_flip = torch.flip(img_tensor, dims=[3]) 
        
        # 3. 拼接成 Batch=2 一次性预测
        batch = torch.cat([img_tensor, img_flip], dim=0)
        
        with torch.no_grad():
            logits = model(batch)
            probs = F.softmax(logits, dim=1) # [2, num_classes]
        
        # 4. 取平均
        avg_probs = torch.mean(probs, dim=0) # [num_classes]
        
        pred_idx = torch.argmax(avg_probs).item()
        predicted_class = idx_to_class[pred_idx]
        results.append((image_path.name, predicted_class))
    
    return results


def save_submission(results: List[Tuple[str, str]], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Category"])
        for image_name, category in results:
            writer.writerow([image_name, category])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate test set predictions with TTA")
    parser.add_argument("--checkpoint", type=str, default="outputs/model.pth")
    parser.add_argument("--test-dir", type=str, 
                        default=r"d:\neu-plant-seedling-classification-num2-2025\dataset-for-task2\dataset-for-task2\test")
    parser.add_argument("--output", type=str, default="submission_tta.csv")
    # 注意：预测时的 image-size 必须和训练时一致！
    parser.add_argument("--image-size", type=int, default=256)
    # 预测时需要指定模型架构，必须和训练时一致
    parser.add_argument("--model", type=str, default="efficientnet_b3",
                        help="Model architecture used for training")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model, idx_to_class = load_checkpoint(Path(args.checkpoint), device, args.model)
    print(f"Classes: {idx_to_class}")
    
    print(f"Predicting on test set with TTA (Size={args.image_size})...")
    results = predict_test_set_tta(Path(args.test_dir), model, device, args.image_size, idx_to_class)
    
    print(f"Saving results to {args.output}...")
    save_submission(results, Path(args.output))
    print(f"Done! Generated {len(results)} predictions.")


if __name__ == "__main__":
    main()