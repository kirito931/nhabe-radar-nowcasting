"""
================================================================================
SRC_V3: KIỂM ĐỊNH TÁCH KHỐI THỜI GIAN (TEMPORAL SPLIT: TRAIN 2024 / TEST 2025)
================================================================================
Mục đích:
- Kiểm chứng khả năng tổng quát hóa ngoài thời gian (zero temporal leakage) ở mốc +2h
  (hoặc mốc bất kỳ): huấn luyện & chọn checkpoint hoàn toàn trên dữ liệu năm 2024
  (Stratified K-Fold bên trong năm 2024), sau đó đánh giá mù trên toàn bộ tập dữ liệu
  năm 2025 (unseen held-out test set).
- Tái sử dụng nguyên vẹn kiến trúc ConvNeXt-B, tiền huấn luyện NOAA NEXRAD, Focal Loss,
  Harmonic Early Stopping, Differential LR và Memmap Cache từ pipeline src_v3.

CÁCH CHẠY:
----------
1. Chạy 10-Fold Train 2024 / Test 2025 (mốc +2h):
   python src_v3/train_temporal_split.py --horizon 2h --run_all --skip_existing

2. Chỉ tổng hợp kết quả sau khi đã chạy xong (hoặc kiểm tra tiến độ):
   python src_v3/train_temporal_split.py --horizon 2h --eval_only
================================================================================
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
import torch
from torch.amp import GradScaler, autocast
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Thiết lập UTF-8 tránh lỗi encoding console Windows
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src_v3"))

from early_stopping import CompositeEarlyStopping
from losses import FocalLoss
from model_v3 import build_convnext_v3, get_differential_optimizer
from radar_dataset_v3 import (
    LABEL_MAPPING,
    RadarSequenceDataset,
    compute_smoothed_class_weights,
)


def _resolve_save_path(save_dir: Optional[str] = None, horizon: str = "2h") -> Path:
    if save_dir is None:
        return PROJECT_ROOT / "outputs" / f"checkpoints_v3_temporal_{horizon}"
    p = Path(save_dir)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _resolve_metadata_csv(metadata_csv: Optional[str] = None) -> Path:
    if metadata_csv is None:
        p = PROJECT_ROOT / "outputs" / "metadata" / "dataset_2024_2025_all.csv"
    else:
        p = Path(metadata_csv)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy metadata CSV: {p}")
    return p


def prepare_temporal_dataframes(
    horizon: str = "2h",
    metadata_csv: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Nạp dữ liệu và tách nghiêm ngặt theo thời gian:
    - Pool 2024 (Train + Val): month bắt đầu bằng '2024' và input_time < 2024-12-31 22:00:00
      (vùng đệm 2 giờ trước giao thừa để nhãn +2h không chạm sang năm 2025).
    - Test 2025 (Held-out): month bắt đầu bằng '2025'.
    """
    csv_path = _resolve_metadata_csv(metadata_csv)
    df = pd.read_csv(csv_path)

    raw_target_col = f"label_{horizon}"
    if raw_target_col not in df.columns:
        raise ValueError(f"Không tìm thấy cột {raw_target_col} trong {csv_path.name}")

    df = df.dropna(subset=[raw_target_col]).reset_index(drop=True)
    if df[raw_target_col].dtype == object or isinstance(df[raw_target_col].iloc[0], str):
        df["target_int"] = df[raw_target_col].map(LABEL_MAPPING)
    else:
        df["target_int"] = df[raw_target_col].astype(int)

    df = df.dropna(subset=["target_int"]).reset_index(drop=True)
    df["target_int"] = df["target_int"].astype(int)

    months = df["month"].astype(str)
    input_ts = pd.to_datetime(df["input_time"])
    horizon_hours = int(str(horizon).rstrip("h"))
    cutoff_2024 = pd.Timestamp("2025-01-01 00:00:00") - pd.Timedelta(hours=horizon_hours)

    df_2024 = df[(months.str.startswith("2024")) & (input_ts < cutoff_2024)].reset_index(drop=True)
    df_2025 = df[months.str.startswith("2025")].reset_index(drop=True)

    if len(df_2024) == 0 or len(df_2025) == 0:
        raise ValueError(
            f"Tập dữ liệu không đủ cả 2024 và 2025 (2024: {len(df_2024)}, 2025: {len(df_2025)})."
        )

    return df_2024, df_2025


def _make_loader(
    df: pd.DataFrame,
    is_train: bool,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    dataset = RadarSequenceDataset(df, is_train=is_train, target_col="target_int")
    extra = {}
    if num_workers > 0:
        extra["persistent_workers"] = True
        extra["prefetch_factor"] = 2
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        **extra,
    )


def compute_binary_met_metrics(y_true_bin: np.ndarray, y_pred_bin: np.ndarray) -> Dict[str, float]:
    """Tính CSI, POD, FAR (%) và HSS cho bài toán cảnh báo nhị phân."""
    hits = int(np.sum((y_true_bin == 1) & (y_pred_bin == 1)))
    misses = int(np.sum((y_true_bin == 1) & (y_pred_bin == 0)))
    false_alarms = int(np.sum((y_true_bin == 0) & (y_pred_bin == 1)))
    correct_neg = int(np.sum((y_true_bin == 0) & (y_pred_bin == 0)))

    csi = (hits / max(hits + misses + false_alarms, 1)) * 100.0
    pod = (hits / max(hits + misses, 1)) * 100.0
    far = (false_alarms / max(hits + false_alarms, 1)) * 100.0

    denom = float(
        (hits + misses) * (misses + correct_neg)
        + (hits + false_alarms) * (false_alarms + correct_neg)
    )
    hss = (2.0 * (hits * correct_neg - misses * false_alarms) / denom) if denom > 0 else 0.0

    return {
        "csi": float(csi),
        "pod": float(pod),
        "far": float(far),
        "hss": float(hss),
    }


def compute_multiclass_and_heavy_metrics(targets: np.ndarray, preds: np.ndarray) -> Dict[str, float]:
    """Tính Accuracy, Macro F1 (4 lớp chính 0..3 & 5 lớp) và các chỉ số Heavy+ (>= class 3)."""
    acc = float(accuracy_score(targets, preds) * 100.0)
    mf1_5 = float(f1_score(targets, preds, average="macro", zero_division=0) * 100.0)
    f1_per_cls = f1_score(targets, preds, labels=[0, 1, 2, 3, 4], average=None, zero_division=0)
    mf1_4 = float(np.mean(f1_per_cls[:4]) * 100.0)

    heavy_met = compute_binary_met_metrics(
        (targets >= 3).astype(np.int64),
        (preds >= 3).astype(np.int64),
    )
    return {
        "accuracy": acc,
        "macro_f1_4": mf1_4,
        "macro_f1_5": mf1_5,
        "heavy_csi": heavy_met["csi"],
        "heavy_pod": heavy_met["pod"],
        "heavy_far": heavy_met["far"],
        "heavy_hss": heavy_met["hss"],
    }


@torch.no_grad()
def _predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probs = []
    all_targets = []
    use_amp = device.type == "cuda"

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        with autocast("cuda", enabled=use_amp):
            outputs = model(inputs)
        probs = F.softmax(outputs.float(), dim=-1)
        all_probs.append(probs.cpu())
        all_targets.append(targets.cpu())

    return torch.cat(all_targets, dim=0).numpy(), torch.cat(all_probs, dim=0).numpy()


def train_single_temporal_fold(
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
    checkpoint_path: Optional[str] = None,
    early_stop_metric: str = "harmonic",
    save_dir: Optional[str] = None,
    num_workers: int = 0,
    metadata_csv: Optional[str] = None,
) -> Dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True

    save_path = _resolve_save_path(save_dir=save_dir, horizon=horizon)
    save_path.mkdir(parents=True, exist_ok=True)

    if checkpoint_path is None and pretrained_mode == "nexrad_transfer":
        default_nexrad_ckpt = PROJECT_ROOT / "outputs" / "checkpoints_v3" / "convnext_nexrad_v2_pretrained.pth"
        if default_nexrad_ckpt.exists():
            checkpoint_path = str(default_nexrad_ckpt)
        else:
            print(f"[Thông báo] Chưa có checkpoint NEXRAD ({default_nexrad_ckpt.name}). Fallback về ImageNet-22k.")
            pretrained_mode = "in22k"

    df_2024, df_2025 = prepare_temporal_dataframes(horizon=horizon, metadata_csv=metadata_csv)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    splits = list(skf.split(df_2024, df_2024["target_int"]))
    train_idx, val_idx = splits[fold_idx]

    train_df = df_2024.iloc[train_idx].reset_index(drop=True)
    val_df = df_2024.iloc[val_idx].reset_index(drop=True)

    print("\n" + "=" * 80)
    print(f"[TEMPORAL SPLIT 2024->2025] FOLD {fold_idx}/{k - 1} (MỐC +{horizon}) TRÊN: {device}")
    print(f"-> Train 2024 (9/10): {len(train_df):,} | Val 2024 (1/10): {len(val_df):,} | Test 2025 (Unseen): {len(df_2025):,}")
    print(f"-> Thư mục lưu      : {save_path}")
    print(f"-> Pretrained       : {pretrained_mode.upper()} | Early Stop: {early_stop_metric.upper()} (patience={patience})")
    print(f"-> Loss             : {loss_type.upper()} | Effective Batch: {batch_size * accum_steps} ({batch_size}x{accum_steps})")
    print("=" * 80)

    train_loader = _make_loader(train_df, is_train=True, batch_size=batch_size, num_workers=num_workers)
    val_loader = _make_loader(val_df, is_train=False, batch_size=batch_size, num_workers=num_workers)
    test_loader = _make_loader(df_2025, is_train=False, batch_size=batch_size, num_workers=num_workers)

    if getattr(train_loader.dataset, "use_memmap", False):
        print(f"-> [Memmap Cache] Đã kích hoạt cho Train/Val 2024 và Test 2025 (num_workers={num_workers}).")

    class_weights = compute_smoothed_class_weights(train_df, target_col="target_int").to(device)

    model = build_convnext_v3(
        num_classes=5,
        in_channels=12,
        pretrained_mode=pretrained_mode,
        checkpoint_path=checkpoint_path,
    ).to(device)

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
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=use_amp)

    early_stopper = CompositeEarlyStopping(
        patience=patience,
        min_delta=0.05,
        mode=early_stop_metric,
    )

    best_ckpt_path = save_path / f"best_model_temporal_fold_{fold_idx}.pth"
    history_path = save_path / f"history_temporal_fold_{fold_idx}.csv"
    preds_path = save_path / f"preds_temporal_fold_{fold_idx}.npz"

    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_val_harmonic = 0.0
    best_val_probs = None
    best_val_targets = None
    history = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        ep_start = time.time()

        # --- TRAIN (9/10 năm 2024) ---
        model.train()
        train_loss_t = torch.zeros((), device=device, dtype=torch.float64)
        train_correct_t = torch.zeros((), device=device, dtype=torch.int64)
        train_total = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (inputs, targets) in enumerate(train_loader, start=1):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with autocast("cuda", enabled=use_amp):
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
                cur_acc = (train_correct_t.item() / train_total) * 100.0
                elapsed = time.time() - ep_start
                print(
                    f"\r   -> [Epoch {epoch:02d}/{epochs:02d}] Step {step:03d}/{len(train_loader)} "
                    f"({step / len(train_loader) * 100:4.1f}%) | "
                    f"Train Loss: {cur_loss:.4f} | Train Acc: {cur_acc:5.2f}% | "
                    f"{step / max(elapsed, 1e-6):.2f} batch/s",
                    end="",
                    flush=True,
                )

        current_head_lr = optimizer.param_groups[1]["lr"]
        scheduler.step()
        ep_train_loss = (train_loss_t / train_total).item()
        ep_train_acc = (train_correct_t.item() / train_total) * 100.0

        # --- VALIDATION (1/10 năm 2024) ---
        model.eval()
        val_loss_t = torch.zeros((), device=device, dtype=torch.float64)
        val_total = 0
        all_targets, all_probs = [], []

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                with autocast("cuda", enabled=use_amp):
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                val_loss_t += loss.detach().to(torch.float64) * inputs.size(0)
                val_total += targets.size(0)
                all_probs.append(F.softmax(outputs.float(), dim=-1).cpu())
                all_targets.append(targets.cpu())

        val_probs_ep = torch.cat(all_probs, dim=0).numpy()
        val_targets_ep = torch.cat(all_targets, dim=0).numpy()
        val_preds_ep = np.argmax(val_probs_ep, axis=1)

        ep_val_loss = (val_loss_t / val_total).item()
        ep_val_acc = accuracy_score(val_targets_ep, val_preds_ep) * 100.0
        ep_val_f1 = f1_score(val_targets_ep, val_preds_ep, average="macro", zero_division=0) * 100.0
        ep_val_harmonic = CompositeEarlyStopping.compute_harmonic_score(ep_val_acc, ep_val_f1)
        ep_time = time.time() - ep_start

        is_best, _, status_msg = early_stopper.step(
            val_acc=ep_val_acc,
            val_f1=ep_val_f1,
            val_loss=ep_val_loss,
            epoch=epoch,
        )

        if is_best:
            best_val_acc = ep_val_acc
            best_val_f1 = ep_val_f1
            best_val_harmonic = ep_val_harmonic
            best_val_probs = val_probs_ep
            best_val_targets = val_targets_ep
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
            "time_sec": ep_time,
        })

        print("\r" + " " * 95 + "\r", end="")
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {ep_train_loss:.4f} | Train Acc: {ep_train_acc:5.2f}% | "
            f"Val2024 Loss: {ep_val_loss:.4f} | Val2024 Acc: {ep_val_acc:5.2f}% | "
            f"Val2024 F1: {ep_val_f1:5.2f}% | Harmonic: {ep_val_harmonic:5.2f}% ({ep_time:.1f}s){status_msg}",
            flush=True,
        )

        if early_stopper.early_stop:
            print(f"\n-> [Early Stopping] Dừng sớm tại epoch {epoch} ({early_stop_metric.upper()}).")
            break

    # --- ĐÁNH GIÁ MÙ TRÊN NĂM 2025 VỚI BEST CHECKPOINT ---
    print(f"-> Đang nạp checkpoint tốt nhất ({best_ckpt_path.name}) để suy luận trên Test 2025...")
    state_dict = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    test2025_targets, test2025_probs = _predict_loader(model, test_loader, device)
    test2025_preds = np.argmax(test2025_probs, axis=1)
    test_metrics = compute_multiclass_and_heavy_metrics(test2025_targets, test2025_preds)

    pd.DataFrame(history).to_csv(history_path, index=False)
    np.savez_compressed(
        preds_path,
        val2024_indices=np.array(val_idx),
        val2024_targets=best_val_targets,
        val2024_probs=best_val_probs,
        test2025_targets=test2025_targets,
        test2025_probs=test2025_probs,
    )

    total_min = (time.time() - start_time) / 60.0
    print("\n" + "=" * 80)
    print(f"HOÀN THÀNH TEMPORAL FOLD {fold_idx} TRONG {total_min:.1f} phút")
    print(f"-> Val 2024 : Acc = {best_val_acc:.2f}% | Macro F1 (5L) = {best_val_f1:.2f}% | Harmonic = {best_val_harmonic:.2f}%")
    print(
        f"-> Test 2025: Acc = {test_metrics['accuracy']:.2f}% | "
        f"Macro F1 (4L) = {test_metrics['macro_f1_4']:.2f}% | "
        f"Macro F1 (5L) = {test_metrics['macro_f1_5']:.2f}% | "
        f"Heavy+ CSI = {test_metrics['heavy_csi']:.2f}%"
    )
    print("=" * 80)

    del model, optimizer, scheduler, scaler, criterion, train_loader, val_loader, test_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return test_metrics


def summarize_results(
    k: int = 10,
    horizon: str = "2h",
    save_dir: Optional[str] = None,
    metadata_csv: Optional[str] = None,
) -> Dict:
    """Tổng hợp Mean ± Std từng fold, 10-Fold Ensemble và Persistence Baseline trên Test 2025."""
    save_path = _resolve_save_path(save_dir=save_dir, horizon=horizon)
    df_2024, df_2025 = prepare_temporal_dataframes(horizon=horizon, metadata_csv=metadata_csv)

    per_fold_records = []
    prob_stack = []
    ref_targets = None

    for fold in range(k):
        preds_path = save_path / f"preds_temporal_fold_{fold}.npz"
        if not preds_path.exists():
            continue
        data = np.load(preds_path)
        t = data["test2025_targets"].astype(np.int64)
        p = data["test2025_probs"].astype(np.float64)
        if ref_targets is None:
            ref_targets = t
        elif not np.array_equal(ref_targets, t):
            raise ValueError(f"Nhãn Test 2025 ở fold {fold} không khớp với fold trước đó.")

        m = compute_multiclass_and_heavy_metrics(t, np.argmax(p, axis=1))
        m["fold"] = fold
        per_fold_records.append(m)
        prob_stack.append(p)

    if not per_fold_records:
        raise FileNotFoundError(f"Chưa tìm thấy file preds_temporal_fold_*.npz nào trong {save_path}")

    df_folds = pd.DataFrame(per_fold_records)
    mean_std = {}
    for col in ["accuracy", "macro_f1_4", "macro_f1_5", "heavy_csi", "heavy_pod", "heavy_far", "heavy_hss"]:
        mean_std[col] = {
            "mean": float(df_folds[col].mean()),
            "std": float(df_folds[col].std(ddof=1)) if len(df_folds) > 1 else 0.0,
        }

    ens_probs = np.mean(np.stack(prob_stack, axis=0), axis=0)
    ens_preds = np.argmax(ens_probs, axis=1)
    ensemble_metrics = compute_multiclass_and_heavy_metrics(ref_targets, ens_preds)

    # Persistence Baseline trên tập Test 2025 (dùng label_0h quan trắc thực tế tại t0)
    persistence_metrics = None
    if "label_0h" in df_2025.columns:
        valid_mask = df_2025["label_0h"].notna()
        pers_mapped = df_2025.loc[valid_mask, "label_0h"].map(LABEL_MAPPING)
        valid_mask_2 = pers_mapped.notna()
        if valid_mask_2.any():
            y_true_pers = df_2025.loc[valid_mask, "target_int"].loc[valid_mask_2].to_numpy(dtype=np.int64)
            y_pred_pers = pers_mapped.loc[valid_mask_2].to_numpy(dtype=np.int64)
            persistence_metrics = compute_multiclass_and_heavy_metrics(y_true_pers, y_pred_pers)
            persistence_metrics["n_samples"] = int(len(y_true_pers))

    summary = {
        "protocol": "Temporal Block Split (Train/Val: 2024 with 2h boundary buffer | Test: 2025 Unseen)",
        "horizon": horizon,
        "n_2024_pool": int(len(df_2024)),
        "n_2025_test": int(len(df_2025)),
        "folds_completed": [int(r["fold"]) for r in per_fold_records],
        "per_fold_metrics": per_fold_records,
        "test2025_per_fold_mean_std": mean_std,
        "test2025_ensemble_metrics": ensemble_metrics,
        "test2025_persistence_baseline": persistence_metrics,
    }

    out_json = save_path / "temporal_2024_to_2025_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "#" * 80)
    print(f"# TỔNG HỢP TEMPORAL SPLIT (TRAIN 2024 -> TEST 2025, MỐC +{horizon}, {len(per_fold_records)}/{k} FOLDS)")
    print("#" * 80)
    print(f"Số mẫu Pool 2024 : {len(df_2024):,} | Số mẫu Test 2025 : {len(df_2025):,}")
    print("\n[1] Trung bình từng Fold trên Test 2025 (Mean ± Std):")
    print(f"  - Accuracy      : {mean_std['accuracy']['mean']:.2f}% ± {mean_std['accuracy']['std']:.2f}%")
    print(f"  - Macro F1 (4L) : {mean_std['macro_f1_4']['mean']:.2f}% ± {mean_std['macro_f1_4']['std']:.2f}%")
    print(f"  - Macro F1 (5L) : {mean_std['macro_f1_5']['mean']:.2f}% ± {mean_std['macro_f1_5']['std']:.2f}%")
    print(f"  - Heavy+ CSI    : {mean_std['heavy_csi']['mean']:.2f}% ± {mean_std['heavy_csi']['std']:.2f}%")
    print(f"  - Heavy+ POD    : {mean_std['heavy_pod']['mean']:.2f}% ± {mean_std['heavy_pod']['std']:.2f}%")
    print(f"  - Heavy+ FAR    : {mean_std['heavy_far']['mean']:.2f}% ± {mean_std['heavy_far']['std']:.2f}%")
    print(f"  - Heavy+ HSS    : {mean_std['heavy_hss']['mean']:.4f} ± {mean_std['heavy_hss']['std']:.4f}")

    print("\n[2] Ensemble trung bình xác suất các Folds trên Test 2025:")
    print(f"  - Accuracy      : {ensemble_metrics['accuracy']:.2f}%")
    print(f"  - Macro F1 (4L) : {ensemble_metrics['macro_f1_4']:.2f}%")
    print(f"  - Macro F1 (5L) : {ensemble_metrics['macro_f1_5']:.2f}%")
    print(
        f"  - Heavy+ CSI    : {ensemble_metrics['heavy_csi']:.2f}% | "
        f"POD: {ensemble_metrics['heavy_pod']:.2f}% | "
        f"FAR: {ensemble_metrics['heavy_far']:.2f}% | "
        f"HSS: {ensemble_metrics['heavy_hss']:.4f}"
    )

    if persistence_metrics is not None:
        print(f"\n[3] Persistence Baseline trên Test 2025 (N = {persistence_metrics['n_samples']:,}):")
        print(f"  - Accuracy      : {persistence_metrics['accuracy']:.2f}%")
        print(
            f"  - Heavy+ CSI    : {persistence_metrics['heavy_csi']:.2f}% | "
            f"POD: {persistence_metrics['heavy_pod']:.2f}% | "
            f"FAR: {persistence_metrics['heavy_far']:.2f}% | "
            f"HSS: {persistence_metrics['heavy_hss']:.4f}"
        )

    print(f"\n-> Đã lưu báo cáo tổng hợp tại: {out_json}")
    print("#" * 80)
    return summary


def run_all_temporal_folds(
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
    checkpoint_path: Optional[str] = None,
    early_stop_metric: str = "harmonic",
    save_dir: Optional[str] = None,
    num_workers: int = 0,
    start_fold: int = 0,
    skip_existing: bool = False,
    metadata_csv: Optional[str] = None,
):
    save_path = _resolve_save_path(save_dir=save_dir, horizon=horizon)
    save_path.mkdir(parents=True, exist_ok=True)

    for fold in range(start_fold, k):
        ckpt = save_path / f"best_model_temporal_fold_{fold}.pth"
        hist = save_path / f"history_temporal_fold_{fold}.csv"
        preds = save_path / f"preds_temporal_fold_{fold}.npz"
        if skip_existing and ckpt.exists() and hist.exists() and preds.exists():
            print(f"-> [Skip Fold {fold}] Đã hoàn tất trước đó tại {save_path}. Bỏ qua!")
            continue

        train_single_temporal_fold(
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
            metadata_csv=metadata_csv,
        )

    summarize_results(k=k, horizon=horizon, save_dir=save_dir, metadata_csv=metadata_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Kiểm định tách khối thời gian Train 2024 / Test 2025 (10-Fold trong 2024)"
    )
    parser.add_argument("--horizon", type=str, default="2h", help="Mốc thời gian dự báo (0h, 1h, 2h, 3h)")
    parser.add_argument("--k", type=int, default=10, help="Số fold bên trong tập 2024")
    parser.add_argument("--fold", type=int, default=0, help="Số thứ tự fold cần chạy (0..k-1)")
    parser.add_argument("--run_all", action="store_true", help="Chạy tự động liên tục từ start_fold đến k-1")
    parser.add_argument("--start_fold", type=int, default=0, help="Fold bắt đầu khi dùng --run_all")
    parser.add_argument("--skip_existing", action="store_true", help="Bỏ qua các fold đã hoàn tất")
    parser.add_argument("--eval_only", action="store_true", help="Chỉ tổng hợp kết quả từ các fold đã lưu")
    parser.add_argument("--epochs", type=int, default=35, help="Số epochs tối đa")
    parser.add_argument("--patience", type=int, default=8, help="Patience cho Early Stopping")
    parser.add_argument("--loss_type", type=str, default="focal", choices=["focal", "weighted_ce", "ce"], help="Hàm mất mát")
    parser.add_argument("--batch_size", type=int, default=12, help="Batch size mỗi bước")
    parser.add_argument("--accum_steps", type=int, default=3, help="Số bước tích lũy gradient")
    parser.add_argument("--num_workers", type=int, default=0, help="Số worker đọc dữ liệu song song")
    parser.add_argument("--early_stop_metric", type=str, default="harmonic", choices=["harmonic", "both_peak", "acc", "f1", "loss"], help="Tiêu chí dừng sớm")
    parser.add_argument("--pretrained_mode", type=str, default="nexrad_transfer", choices=["nexrad_transfer", "in22k"], help="Chế độ trọng số tiền huấn luyện")
    parser.add_argument("--checkpoint", type=str, default=None, help="Đường dẫn file trọng số NEXRAD")
    parser.add_argument("--save_dir", type=str, default=None, help="Thư mục lưu checkpoints (mặc định: outputs/checkpoints_v3_temporal_<horizon>)")
    parser.add_argument("--lr", type=float, default=5e-5, help="Tốc độ học cơ sở cho classifier head")
    parser.add_argument("--backbone_factor", type=float, default=0.2, help="Hệ số giảm lr cho backbone")
    parser.add_argument("--metadata_csv", type=str, default=None, help="Đường dẫn file dataset CSV")
    args = parser.parse_args()

    if args.eval_only:
        summarize_results(
            k=args.k,
            horizon=args.horizon,
            save_dir=args.save_dir,
            metadata_csv=args.metadata_csv,
        )
    elif args.run_all:
        run_all_temporal_folds(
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
            metadata_csv=args.metadata_csv,
        )
    else:
        train_single_temporal_fold(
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
            metadata_csv=args.metadata_csv,
        )
