import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from sklearn.model_selection import StratifiedKFold

from Task2.data import build_transforms
from model import create_model
from Task2.utils import set_seed, train_one_epoch, evaluate, save_checkpoint, save_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="K-fold training for plant classifier")
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Path to dataset root containing train/ and test/",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs_kfold",
        help="Directory to save checkpoints for all folds and models",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        required=True,
        help=(
            "List of model names to train, e.g.: "
            "efficientnet_b3 timm_efficientnet_b4 convnext_tiny"
        ),
    )
    parser.add_argument("--n-splits", type=int, default=5, help="Number of folds (K)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument(
        "--patience", type=int, default=15, help="Early stopping patience per fold"
    )
    parser.add_argument(
        "--no-pretrained", action="store_true", help="Disable ImageNet pretraining"
    )
    return parser.parse_args()


def create_kfold_loaders(
    data_dir: Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
    n_splits: int,
    seed: int,
) -> Tuple[List[DataLoader], List[DataLoader], List[str]]:
    """
    使用 StratifiedKFold 生成每个 fold 对应的 train/val DataLoader。
    返回:
        - train_loaders: 长度为 n_splits 的列表
        - val_loaders:   长度为 n_splits 的列表
        - class_names:   类别名称列表
    """
    train_dir = data_dir / "train"

    train_transform, eval_transform = build_transforms(image_size)

    # 一个用于训练 transform 的完整数据集
    full_train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    # 一个用于验证 transform 的完整数据集
    full_val_dataset = datasets.ImageFolder(train_dir, transform=eval_transform)

    targets = np.array(full_train_dataset.targets)
    class_names = full_train_dataset.classes

    skf = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )

    train_loaders: List[DataLoader] = []
    val_loaders: List[DataLoader] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(targets)), targets)):
        print(f"[KFold] Preparing fold {fold_idx + 1}/{n_splits} "
              f"(train={len(train_idx)}, val={len(val_idx)})")

        train_subset = Subset(full_train_dataset, train_idx.tolist())
        val_subset = Subset(full_val_dataset, val_idx.tolist())

        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        train_loaders.append(train_loader)
        val_loaders.append(val_loader)

    return train_loaders, val_loaders, class_names


def train_one_model_on_folds(
    model_name: str,
    train_loaders: List[DataLoader],
    val_loaders: List[DataLoader],
    class_names: List[str],
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    """
    对给定模型，在所有 fold 上依次训练并保存最佳 checkpoint。
    """
    n_splits = len(train_loaders)
    base_output_dir = Path(args.output_dir) / model_name
    base_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n========== Training model {model_name} on {n_splits}-fold ==========")

    for fold_idx, (train_loader, val_loader) in enumerate(
        zip(train_loaders, val_loaders)
    ):
        print("\n" + "#" * 70)
        print(f"[Model {model_name}] Fold {fold_idx + 1}/{n_splits}")
        print("#" * 70)

        # 每个 fold 使用不同的 seed，保证一定多样性
        fold_seed = args.seed + fold_idx
        set_seed(fold_seed)

        model = create_model(
            num_classes=len(class_names),
            pretrained=not args.no_pretrained,
            model_name=model_name,
        )
        model.to(device)

        criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )

        best_f1 = 0.0
        patience_counter = 0

        fold_output_dir = base_output_dir / f"fold_{fold_idx}"
        fold_output_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, args.epochs + 1):
            print("=" * 60)
            print(
                f"[{model_name}][Fold {fold_idx + 1}] "
                f"Epoch {epoch}/{args.epochs}"
            )

            train_loss, train_acc = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                use_mixup=True,  # 开启 Mixup
            )
            val_loss, val_acc, val_f1 = evaluate(
                model, val_loader, criterion, device
            )

            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            print(f"LR: {current_lr:.6f}")
            print(
                f"train loss: {train_loss:.4f} "
                f"(approx acc: {train_acc:.4f})"
            )
            print(
                f"val   loss: {val_loss:.4f} "
                f"acc: {val_acc:.4f} macro_f1: {val_f1:.4f}"
            )

            metrics = {
                "model": model_name,
                "fold": fold_idx,
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_f1": val_f1,
            }
            save_metrics(metrics, fold_output_dir)

            if val_f1 > best_f1:
                best_f1 = val_f1
                patience_counter = 0

                # ImageFolder + Subset 结构下，真正的 ImageFolder 在 dataset.dataset
                class_to_idx = train_loader.dataset.dataset.class_to_idx
                model_path = save_checkpoint(
                    model, class_to_idx, fold_output_dir
                )
                print(
                    f"[*] Saved new best model for "
                    f"{model_name} fold {fold_idx} to {model_path} "
                    f"(val_macro_f1={best_f1:.4f})"
                )
            else:
                patience_counter += 1
                print(
                    f"No improvement. Patience: "
                    f"{patience_counter}/{args.patience}"
                )

            if patience_counter >= args.patience:
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"for {model_name} fold {fold_idx}"
                )
                break

        print(
            f"[Model {model_name}] Fold {fold_idx + 1}/{n_splits} "
            f"best val macro F1: {best_f1:.4f}"
        )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_dir = Path(args.data_dir)
    train_loaders, val_loaders, class_names = create_kfold_loaders(
        data_dir=data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        n_splits=args.n_splits,
        seed=args.seed,
    )

    for model_name in args.models:
        train_one_model_on_folds(
            model_name=model_name,
            train_loaders=train_loaders,
            val_loaders=val_loaders,
            class_names=class_names,
            args=args,
            device=device,
        )

    print("\nAll K-fold trainings finished.")


if __name__ == "__main__":
    main()
