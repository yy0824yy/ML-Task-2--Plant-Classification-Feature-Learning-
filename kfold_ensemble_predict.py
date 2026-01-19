import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from Task2.data import create_test_loader
from model import create_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "K-fold + multi-model ensemble prediction with simple TTA "
            "(horizontal flip)"
        )
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Path to dataset root containing train/ and test/",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="submission_ensemble.csv",
        help="Path to save submission csv",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=320,
        help="Image size used in training (must match checkpoints)",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        required=True,
        help=(
            "Model names corresponding to checkpoint directories, e.g.: "
            "timm_efficientnet_b4 convnext_tiny"
        ),
    )
    parser.add_argument(
        "--checkpoint-dirs",
        type=str,
        nargs="+",
        required=True,
        help=(
            "Directories for each model, each containing one or more .pth "
            "checkpoints (e.g. folds). Must have same length as --models."
        ),
    )
    parser.add_argument(
        "--weights",
        type=float,
        nargs="*",
        default=None,
        help=(
            "Optional weights for each model (not each checkpoint). "
            "If omitted, all models are equally weighted. "
            "Length must equal number of models when provided."
        ),
    )
    parser.add_argument(
        "--no-tta",
        action="store_true",
        help="Disable TTA (only use original images, no horizontal flip)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on (e.g. 'cuda' or 'cpu')",
    )
    return parser.parse_args()


def load_checkpoints_for_model(
    model_name: str, ckpt_dir: Path, device: torch.device
) -> Tuple[List[torch.nn.Module], List[dict]]:
    """
    从给定目录加载一个模型架构的所有 checkpoint。
    返回:
        - models: 已经 load_state_dict 并 to(device) 的模型列表
        - meta_list: 每个 checkpoint 对应的元信息 (包括 class_to_idx)
    """
    # 递归搜索所有 .pth 文件（支持子目录结构）
    ckpt_paths = sorted(ckpt_dir.rglob("*.pth"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No .pth checkpoints found in {ckpt_dir}")

    models: List[torch.nn.Module] = []
    meta_list: List[dict] = []

    print(f"\n[Ensemble] Loading {len(ckpt_paths)} checkpoints for {model_name}:")
    for path in ckpt_paths:
        print(f"  - {path}")

        ckpt = torch.load(path, map_location=device)
        class_to_idx = ckpt["class_to_idx"]
        num_classes = len(class_to_idx)

        model = create_model(
            num_classes=num_classes,
            pretrained=False,
            model_name=model_name,
        )
        model.load_state_dict(ckpt["model_state"])
        model.to(device)
        model.eval()

        models.append(model)
        meta_list.append({"path": path, "class_to_idx": class_to_idx})

    return models, meta_list


def predict_logits_with_tta(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_tta: bool = True,
) -> torch.Tensor:
    """
    对一个模型在整个 test_loader 上做预测，返回 [N, C] 的 logits。
    如果 use_tta=True，则对原图+水平翻转做预测并平均 logits。
    """
    all_logits: List[torch.Tensor] = []

    with torch.no_grad():
        for batch_data in tqdm(test_loader, desc="Predicting", leave=False):
            # 处理数据返回格式：有些返回只有图像，有些返回 (图像, 路径)
            if isinstance(batch_data, (tuple, list)):
                images = batch_data[0]
            else:
                images = batch_data
            
            images = images.to(device)
            logits = model(images)

            if use_tta:
                # 水平翻转 TTA
                flipped = torch.flip(images, dims=[3])
                logits_flip = model(flipped)
                logits = (logits + logits_flip) / 2.0

            all_logits.append(logits.detach().cpu())

    return torch.cat(all_logits, dim=0)


def ensemble_models_over_logits(
    logits_list: List[torch.Tensor],
    weights: List[float],
) -> torch.Tensor:
    """
    在 logits 层面做加权平均。
    logits_list: 每个模型 (可能包含多个 fold 的平均结果) 的 [N, C] logits。
    weights: 对应的权重，长度与 logits_list 相同。
    """
    if len(logits_list) != len(weights):
        raise ValueError("len(logits_list) must equal len(weights)")

    w = np.array(weights, dtype=np.float32)
    if np.any(w < 0):
        raise ValueError("weights must be non-negative")
    if np.all(w == 0):
        raise ValueError("at least one weight must be positive")

    w = w / w.sum()  # 归一化
    logits_agg = torch.zeros_like(logits_list[0])

    for logit, weight in zip(logits_list, w):
        logits_agg += logit * float(weight)

    return logits_agg


def save_submission(
    image_paths: List[Path],
    preds: np.ndarray,
    idx_to_class: List[str],
    output_path: Path,
) -> None:
    """
    将预测结果保存为 Kaggle 所需的 submission.csv 格式
    (假定 ID 为文件名，标签为类别名字符串)。
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Category"])
        for path, pred_idx in zip(image_paths, preds):
            image_name = path.name  # 包含扩展名
            category = idx_to_class[int(pred_idx)]
            writer.writerow([image_name, category])

    print(f"\nSaved submission to: {output_path}")


def main() -> None:
    args = parse_args()

    if len(args.models) != len(args.checkpoint_dirs):
        raise ValueError(
            "Number of --models must match number of --checkpoint-dirs"
        )

    if args.weights is not None and len(args.weights) != len(args.models):
        raise ValueError(
            "When provided, number of --weights must equal number of --models"
        )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_dir = Path(args.data_dir)
    
    # 第一次加载收集图像路径
    test_dir = data_dir / "test"
    all_test_paths = sorted(
        [p for p in test_dir.glob("*.png")] +
        [p for p in test_dir.glob("*.jpg")] +
        [p for p in test_dir.glob("*.jpeg")]
    )
    print(f"Found {len(all_test_paths)} test images")
    
    # 创建不返回路径的测试 loader（避免 collate 问题）
    test_loader = create_test_loader(
        data_dir=data_dir,
        batch_size=32,
        num_workers=0,
        image_size=args.image_size,
    )
    
    # 使用文件系统路径而不是从 DataLoader 获取
    image_paths: List[Path] = all_test_paths

    all_models_logits: List[torch.Tensor] = []
    global_idx_to_class: List[str] = []
    global_class_to_idx: dict = {}

    for model_name, ckpt_dir_str in zip(args.models, args.checkpoint_dirs):
        ckpt_dir = Path(ckpt_dir_str)
        models, meta_list = load_checkpoints_for_model(
            model_name, ckpt_dir, device
        )

        # 检查/初始化全局类别映射
        class_to_idx = meta_list[0]["class_to_idx"]
        if not global_class_to_idx:
            global_class_to_idx = class_to_idx
            # 按 idx 排序还原 idx_to_class
            global_idx_to_class = [
                cls for cls, _ in sorted(
                    class_to_idx.items(), key=lambda x: x[1]
                )
            ]
            print("\n[Ensemble] Using class mapping:")
            for idx, cls in enumerate(global_idx_to_class):
                print(f"  {idx}: {cls}")
        else:
            # 确保不同模型的 class_to_idx 完全一致
            if class_to_idx != global_class_to_idx:
                raise ValueError(
                    "class_to_idx mismatch between checkpoints. "
                    "Please ensure all models are trained on the same dataset "
                    "with identical class mappings."
                )

        # 对该模型架构的多个 fold checkpoint 做 logits 平均
        fold_logits_list: List[torch.Tensor] = []
        for m in models:
            logits = predict_logits_with_tta(
                m, test_loader, device, use_tta=not args.no_tta
            )
            fold_logits_list.append(logits)

        # 先在 fold 维度均值
        model_logits = torch.stack(fold_logits_list, dim=0).mean(dim=0)
        all_models_logits.append(model_logits)

    # 如果没有指定 weights，则所有模型权重相等
    if args.weights is None:
        weights = [1.0] * len(all_models_logits)
    else:
        weights = args.weights

    # 在模型维度做加权平均 (logits 层面)
    ensemble_logits = ensemble_models_over_logits(all_models_logits, weights)
    # 取 argmax 作为最终预测
    ensemble_preds = torch.argmax(ensemble_logits, dim=1).numpy()

    # 保存 submission
    save_submission(
        image_paths=image_paths,
        preds=ensemble_preds,
        idx_to_class=global_idx_to_class,
        output_path=Path(args.output),
    )

    print(f"\nDone! Generated {len(image_paths)} ensemble predictions.")


if __name__ == "__main__":
    main()
