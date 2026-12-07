"""Stage-2 Stratified K-Fold transfer learning on Nha Be radar dataset."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

# Thiết lập UTF-8 tránh lỗi encoding console Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src_v3"))

from model_v3 import build_convnext_v3, get_differential_optimizer
from early_stopping import CompositeEarlyStopping
from radar_dataset_v3 import get_v3_kfold_loaders
from losses import FocalLoss


def _resolve_save_path(save_dir: str = None, horizon: str = "2h") -> Path:
    if save_dir is None:
        folder_name = "checkpoints_v3" if horizon == "2h" else f"checkpoints_v3_{horizon}"
        return PROJECT_ROOT / "outputs" / folder_name
    return Path(save_dir) if Path(save_dir).is_absolute() else PROJECT_ROOT / save_dir


def train_single_fold_v3(
    fold_idx: int,
    k: int = 10,
    epochs: int = 35,
    patience: int = 8,
    loss_type: str = "focal",
    base_lr: float = 5e-5,
    backbone_lr_factor: float = 0.2,
    batch_size: int = 12,
    accum_steps: int = 3,
    horizon: str = "2h",
    pretrained_mode: str = "nexrad_transfer",
    checkpoint_path: str = None,
    early_stop_metric: str = "harmonic",
    save_dir: str = None,
    num_workers: int = 0,
    metadata_csv: str = None
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    save_path = _resolve_save_path(save_dir=save_dir, horizon=horizon)
    save_path.mkdir(parents=True, exist_ok=True)

    if checkpoint_path is None and pretrained_mode == "nexrad_transfer":
        default_nexrad_ckpt = PROJECT_ROOT / "outputs" / "checkpoints_v3" / "convnext_nexrad_v2_pretrained.pth"
        if default_nexrad_ckpt.exists():
            checkpoint_path = str(default_nexrad_ckpt)
        else:
            print(f"[WARN] NEXRAD checkpoint not found ({default_nexrad_ckpt.name}); falling back to in22k.")
            pretrained_mode = "in22k"

    print(
        f"\n[INFO] Fold {fold_idx}/{k-1} (+{horizon}) | device={device} | mode={pretrained_mode} | "
        f"stop={early_stop_metric} (patience={patience}) | loss={loss_type} | "
        f"lr=(bb:{base_lr * backbone_lr_factor:.2e}, head:{base_lr:.2e}) | "
        f"batch={batch_size}x{accum_steps} | workers={num_workers} | out={save_path}"
    )

    best_ckpt_path = save_path / f"best_model_v3_fold_{fold_idx}.pth"
    history_path = save_path / f"history_v3_fold_{fold_idx}.csv"
    val_preds_path = save_path / f"val_preds_v3_fold_{fold_idx}.npz"

    # 1. DataLoader phân tầng 10-Fold
    train_loader, val_loader, val_indices, class_weights = get_v3_kfold_loaders(
        fold_idx=fold_idx,
        k=k,
        horizon=horizon,
        batch_size=batch_size,
        num_workers=num_workers,
        metadata_csv=metadata_csv
    )
    class_weights = class_weights.to(device)

    # 2. Xây dựng mô hình với học chuyển giao
    model = build_convnext_v3(
        num_classes=5,
        in_channels=12,
        pretrained_mode=pretrained_mode,
        checkpoint_path=checkpoint_path
    ).to(device)

    # 3. Hàm mất mát & Tối ưu hóa phân tầng
    if loss_type == "focal":
        criterion = FocalLoss(alpha=class_weights, gamma=2.0, label_smoothing=0.1)
    elif loss_type == "weighted_ce":
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = get_differential_optimizer(
        model,
        base_lr=base_lr,
        backbone_lr_factor=backbone_lr_factor,
        weight_decay=1e-2
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler('cuda', enabled=(device.type == 'cuda'))

    # 4. Tiêu chí dừng sớm kết hợp
    early_stopper = CompositeEarlyStopping(
        patience=patience,
        min_delta=0.05,
        mode=early_stop_metric
    )

    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_val_harmonic = 0.0
    best_val_probs = None
    best_val_targets = None
    history = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        ep_start = time.time()

        # --- A. TRAINING PHASE ---
        model.train()
        train_loss_t = torch.zeros((), device=device, dtype=torch.float64)
        train_correct_t = torch.zeros((), device=device, dtype=torch.int64)
        train_total = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (inputs, targets) in enumerate(train_loader, start=1):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with autocast('cuda', enabled=(device.type == 'cuda')):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                scaled_loss = loss / accum_steps

            scaler.scale(scaled_loss).backward()

            if step % accum_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            train_loss_t += loss.detach().to(torch.float64) * inputs.size(0)
            preds = outputs.argmax(dim=1)
            train_correct_t += (preds == targets).sum()
            train_total += targets.size(0)

            if step % 100 == 0 or step == len(train_loader):
                cur_loss = (train_loss_t / train_total).item()
                cur_acc = (train_correct_t.item() / train_total) * 100
                elapsed = time.time() - ep_start
                print(
                    f"\r   -> [Epoch {epoch:02d}/{epochs:02d}] Step {step:03d}/{len(train_loader)} "
                    f"({step/len(train_loader)*100:4.1f}%) | "
                    f"Train Loss: {cur_loss:.4f} | Train Acc: {cur_acc:5.2f}% | "
                    f"Tốc độ: {step/max(elapsed, 1e-6):.2f} batch/s",
                    end="",
                    flush=True
                )

        current_head_lr = optimizer.param_groups[1]["lr"]
        scheduler.step()
        ep_train_loss = (train_loss_t / train_total).item()
        ep_train_acc = (train_correct_t.item() / train_total) * 100

        # --- B. VALIDATION PHASE ---
        model.eval()
        val_loss_t = torch.zeros((), device=device, dtype=torch.float64)
        val_total = 0
        all_targets = []
        all_probs = []

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                with autocast('cuda', enabled=(device.type == 'cuda')):
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)

                val_loss_t += loss.detach().to(torch.float64) * inputs.size(0)
                val_total += targets.size(0)
                probs = F.softmax(outputs.float(), dim=-1)

                all_probs.append(probs.cpu())
                all_targets.append(targets.cpu())

        val_probs_epoch = torch.cat(all_probs, dim=0).numpy()
        val_targets_epoch = torch.cat(all_targets, dim=0).numpy()
        val_preds_epoch = np.argmax(val_probs_epoch, axis=1)

        ep_val_loss = (val_loss_t / val_total).item()
        ep_val_acc = accuracy_score(val_targets_epoch, val_preds_epoch) * 100
        ep_val_f1 = f1_score(val_targets_epoch, val_preds_epoch, average='macro') * 100
        ep_val_harmonic = CompositeEarlyStopping.compute_harmonic_score(ep_val_acc, ep_val_f1)
        ep_time = time.time() - ep_start

        # Đánh giá dừng sớm theo tiêu chí kết hợp
        is_best, current_score, status_msg = early_stopper.step(
            val_acc=ep_val_acc,
            val_f1=ep_val_f1,
            val_loss=ep_val_loss,
            epoch=epoch
        )

        if is_best:
            best_val_acc = ep_val_acc
            best_val_f1 = ep_val_f1
            best_val_harmonic = ep_val_harmonic
            best_val_probs = val_probs_epoch
            best_val_targets = val_targets_epoch
            torch.save(model.state_dict(), best_ckpt_path)

        history.append({
            "epoch": epoch,
            "train_loss": ep_train_loss,
            "train_acc": ep_train_acc,
            "val_loss": ep_val_loss,
            "val_acc": ep_val_acc,
            "val_f1": ep_val_f1,
            "val_harmonic": ep_val_harmonic,
            "head_lr": current_head_lr,
            "time_sec": ep_time
        })

        print("\r" + " " * 95 + "\r", end="")
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {ep_train_loss:.4f} | Train Acc: {ep_train_acc:5.2f}% | "
            f"Val Loss: {ep_val_loss:.4f} | Val Acc: {ep_val_acc:5.2f}% | "
            f"Val F1: {ep_val_f1:5.2f}% | Harmonic: {ep_val_harmonic:5.2f}% ({ep_time:.1f}s){status_msg}",
            flush=True
        )

        if early_stopper.early_stop:
            print(f"[INFO] Early stopping triggered at epoch {epoch} ({early_stop_metric}).")
            break

    pd.DataFrame(history).to_csv(history_path, index=False)
    np.savez_compressed(
        val_preds_path,
        val_indices=np.array(val_indices),
        val_targets=best_val_targets,
        val_probs=best_val_probs
    )

    total_time = (time.time() - start_time) / 60
    print(
        f"[INFO] Fold {fold_idx} done in {total_time:.1f}m | "
        f"acc={best_val_acc:.2f}%, f1={best_val_f1:.2f}%, harmonic={best_val_harmonic:.2f}% | "
        f"ckpt={best_ckpt_path.name}"
    )

    del model, optimizer, scheduler, scaler, criterion, train_loader, val_loader
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_val_acc, best_val_f1, best_val_harmonic


def run_all_folds_v3(
    k: int = 10,
    epochs: int = 35,
    patience: int = 8,
    loss_type: str = "focal",
    base_lr: float = 5e-5,
    backbone_lr_factor: float = 0.2,
    batch_size: int = 12,
    accum_steps: int = 3,
    horizon: str = "2h",
    pretrained_mode: str = "nexrad_transfer",
    checkpoint_path: str = None,
    early_stop_metric: str = "harmonic",
    save_dir: str = None,
    num_workers: int = 0,
    start_fold: int = 0,
    skip_existing: bool = False,
    metadata_csv: str = None
):
    save_path = _resolve_save_path(save_dir=save_dir, horizon=horizon)
    print(f"\n[INFO] Running folds {start_fold}..{k-1} (+{horizon}) | mode={pretrained_mode} | stop={early_stop_metric} | out={save_path}")

    acc_list = []
    f1_list = []
    harmonic_list = []

    for fold in range(start_fold, k):
        best_ckpt_path = save_path / f"best_model_v3_fold_{fold}.pth"
        history_path = save_path / f"history_v3_fold_{fold}.csv"
        val_preds_path = save_path / f"val_preds_v3_fold_{fold}.npz"

        if skip_existing and best_ckpt_path.exists() and history_path.exists() and val_preds_path.exists():
            data = np.load(val_preds_path)
            t = data["val_targets"]
            p = np.argmax(data["val_probs"], axis=1)
            acc = accuracy_score(t, p) * 100
            f1 = f1_score(t, p, average="macro") * 100
            h_score = CompositeEarlyStopping.compute_harmonic_score(acc, f1)
            print(f"[INFO] Skipping fold {fold} (acc={acc:.2f}%, f1={f1:.2f}%, harmonic={h_score:.2f}%)")
            acc_list.append(acc)
            f1_list.append(f1)
            harmonic_list.append(h_score)
            continue

        acc, f1, h_score = train_single_fold_v3(
            fold_idx=fold,
            k=k,
            epochs=epochs,
            patience=patience,
            loss_type=loss_type,
            base_lr=base_lr,
            backbone_lr_factor=backbone_lr_factor,
            batch_size=batch_size,
            accum_steps=accum_steps,
            horizon=horizon,
            pretrained_mode=pretrained_mode,
            checkpoint_path=checkpoint_path,
            early_stop_metric=early_stop_metric,
            save_dir=save_dir,
            num_workers=num_workers,
            metadata_csv=metadata_csv
        )
        acc_list.append(acc)
        f1_list.append(f1)
        harmonic_list.append(h_score)

    if acc_list:
        ddof = 1 if len(acc_list) > 1 else 0
        print(
            f"\n[INFO] Summary ({len(acc_list)} folds {start_fold}..{k-1}, +{horizon}): "
            f"Acc={np.mean(acc_list):.2f}%+/-{np.std(acc_list, ddof=ddof):.2f}% | "
            f"MacroF1={np.mean(f1_list):.2f}%+/-{np.std(f1_list, ddof=ddof):.2f}% | "
            f"Harmonic={np.mean(harmonic_list):.2f}%+/-{np.std(harmonic_list, ddof=ddof):.2f}%"
        )
    else:
        print("[WARN] No folds completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện chuyển giao V3 với Harmonic Early Stopping")
    parser.add_argument("--fold", type=int, default=0, help="Số thứ tự fold (0-9)")
    parser.add_argument("--k", type=int, default=10, help="Tổng số fold")
    parser.add_argument("--run_all", action="store_true", help="Chạy tự động liên tục các folds")
    parser.add_argument("--start_fold", type=int, default=0, help="Fold bắt đầu khi dùng --run_all (mặc định: 0)")
    parser.add_argument("--skip_existing", action="store_true", help="Tự động bỏ qua các fold đã hoàn tất khi tiếp tục --run_all")
    parser.add_argument("--epochs", type=int, default=35, help="Số epochs tối đa")
    parser.add_argument("--patience", type=int, default=8, help="Patience cho Early Stopping")
    parser.add_argument("--loss_type", type=str, default="focal", choices=["focal", "weighted_ce", "ce"], help="Hàm mất mát")
    parser.add_argument("--batch_size", type=int, default=12, help="Batch size mỗi bước")
    parser.add_argument("--accum_steps", type=int, default=3, help="Số bước tích lũy gradient")
    parser.add_argument("--num_workers", type=int, default=0, help="Số worker đọc dữ liệu song song (mặc định: 0 tối ưu với memmap trên Windows)")
    parser.add_argument("--early_stop_metric", type=str, default="harmonic", choices=["harmonic", "both_peak", "acc", "f1", "loss"], help="Tiêu chí dừng sớm")
    parser.add_argument("--pretrained_mode", type=str, default="nexrad_transfer", choices=["nexrad_transfer", "in22k"], help="Chế độ trọng số tiền huấn luyện")
    parser.add_argument("--checkpoint", type=str, default=None, help="Đường dẫn file trọng số NEXRAD")
    parser.add_argument("--save_dir", type=str, default=None, help="Thư mục lưu checkpoints (mặc định: outputs/checkpoints_v3 cho +2h, hoặc outputs/checkpoints_v3_<horizon> cho mốc khác)")
    parser.add_argument("--horizon", type=str, default="2h", help="Mốc thời gian dự báo (0h, 1h, 2h, 3h)")
    parser.add_argument("--lr", type=float, default=5e-5, help="Tốc độ học cơ sở")
    parser.add_argument("--backbone_factor", type=float, default=0.2, help="Hệ số giảm lr cho backbone")
    parser.add_argument("--metadata_csv", type=str, default=None, help="Đường dẫn file dataset CSV (mặc định: tự động chọn 24 tháng hoặc 2025)")
    args = parser.parse_args()

    if args.run_all:
        run_all_folds_v3(
            k=args.k,
            epochs=args.epochs,
            patience=args.patience,
            loss_type=args.loss_type,
            base_lr=args.lr,
            backbone_lr_factor=args.backbone_factor,
            batch_size=args.batch_size,
            accum_steps=args.accum_steps,
            horizon=args.horizon,
            pretrained_mode=args.pretrained_mode,
            checkpoint_path=args.checkpoint,
            early_stop_metric=args.early_stop_metric,
            save_dir=args.save_dir,
            num_workers=args.num_workers,
            start_fold=args.start_fold,
            skip_existing=args.skip_existing,
            metadata_csv=args.metadata_csv
        )
    else:
        train_single_fold_v3(
            fold_idx=args.fold,
            k=args.k,
            epochs=args.epochs,
            patience=args.patience,
            loss_type=args.loss_type,
            base_lr=args.lr,
            backbone_lr_factor=args.backbone_factor,
            batch_size=args.batch_size,
            accum_steps=args.accum_steps,
            horizon=args.horizon,
            pretrained_mode=args.pretrained_mode,
            checkpoint_path=args.checkpoint,
            early_stop_metric=args.early_stop_metric,
            save_dir=args.save_dir,
            num_workers=args.num_workers,
            metadata_csv=args.metadata_csv
        )

