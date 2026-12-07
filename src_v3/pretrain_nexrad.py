"""
================================================================================
SRC_V3: GIAI ĐOẠN 1 - TIỀN HUẤN LUYỆN TRÊN DỮ LIỆU NOAA NEXRAD V2 (RADAR PRE-TRAINING)
================================================================================
Mục đích:
- Huấn luyện tiền kỳ mạng ConvNeXt-B (12 kênh) trên kho dữ liệu radar nhiệt đới mở
  NOAA NEXRAD đa trạm (TJUA, KAMX, KBYX, PGUA) đồng nhất thang màu & công thức nhãn Nhà Bè.
- Khởi tạo từ trọng số ImageNet-22k (Meta AI) và tiếp tục huấn luyện (Continued Pre-training).
- Tự động kích hoạt bộ đệm Memmap Cache (`outputs/nexrad_cached`) nếu có để đạt tốc độ ~10x.
- Tích hợp AMP FP16, Gradient Accumulation và Composite Early Stopping (Harmonic).
- Kết quả lưu mặc định: `outputs/checkpoints_v3/convnext_nexrad_v2_pretrained.pth`.

CÁCH CHẠY:
----------
python src_v3/pretrain_nexrad.py --epochs 25 --patience 6 --batch_size 12 --accum_steps 3
================================================================================
"""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "src_v3"))

from model_v3 import build_convnext_v3
from early_stopping import CompositeEarlyStopping
from radar_dataset_v3 import RadarSequenceDataset, compute_smoothed_class_weights
from losses import FocalLoss

CLASS_NAMES = ["Clear", "Light rain", "Moderate rain", "Heavy rain", "Very heavy rain"]


LABEL_MAPPING = {
    "Clear": 0,
    "Light rain": 1,
    "Moderate rain": 2,
    "Heavy rain": 3,
    "Very heavy rain": 4
}


def pretrain_on_nexrad(
    metadata_csv: Path | str = None,
    cache_dir: Path | str = None,
    save_ckpt: Path | str = None,
    horizon: str = "2h",
    epochs: int = 25,
    patience: int = 6,
    base_lr: float = 5e-5,
    batch_size: int = 12,
    accum_steps: int = 3,
    num_workers: int = 0,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    if metadata_csv is None:
        v2_csv = PROJECT_ROOT / "outputs" / "metadata" / "nexrad_v2_dataset.csv"
        v1_csv = PROJECT_ROOT / "outputs" / "metadata" / "nexrad_tjua_dataset.csv"
        metadata_csv = v2_csv if v2_csv.exists() else v1_csv

    csv_path = Path(metadata_csv) if Path(metadata_csv).is_absolute() else PROJECT_ROOT / metadata_csv
    if not csv_path.exists():
        print(f"\n[LỖI] Không tìm thấy file dữ liệu NEXRAD tại: {csv_path}")
        print("Vui lòng chạy trước: python src_v3/nexrad_downloader.py --preset tropical_medium\n")
        return

    if cache_dir is None:
        resolved_cache = PROJECT_ROOT / "outputs" / "nexrad_cached"
    else:
        resolved_cache = Path(cache_dir) if Path(cache_dir).is_absolute() else PROJECT_ROOT / cache_dir

    save_dir = PROJECT_ROOT / "outputs" / "checkpoints_v3"
    save_dir.mkdir(parents=True, exist_ok=True)
    if save_ckpt is None:
        best_ckpt_path = save_dir / "convnext_nexrad_v2_pretrained.pth"
    else:
        best_ckpt_path = Path(save_ckpt) if Path(save_ckpt).is_absolute() else PROJECT_ROOT / save_ckpt
    history_path = best_ckpt_path.with_name(f"{best_ckpt_path.stem}_history.csv")

    df = pd.read_csv(csv_path)
    horizon_label_col = f"label_{horizon}"
    if horizon_label_col in df.columns:
        df = df.dropna(subset=[horizon_label_col]).reset_index(drop=True)
        df["target_int"] = df[horizon_label_col].map(LABEL_MAPPING)
        target_col = "target_int"
    else:
        target_col = "target_class"
    df[target_col] = df[target_col].astype(int)

    # Nếu có lớp chỉ có 1 mẫu hiếm khi stratify, xử lý an toàn
    vc = df[target_col].value_counts()
    stratify_col = df[target_col] if (vc.min() >= 2 and len(vc) > 1) else None
    train_df, val_df = train_test_split(df, test_size=0.15, random_state=42, stratify=stratify_col)
    class_weights = compute_smoothed_class_weights(train_df, target_col=target_col).to(device)

    train_dataset = RadarSequenceDataset(train_df, is_train=True, target_col=target_col, cache_dir=resolved_cache)
    val_dataset = RadarSequenceDataset(val_df, is_train=False, target_col=target_col, cache_dir=resolved_cache)

    print("=" * 80)
    print(f"[SRC_V3] BẮT ĐẦU TIỀN HUẤN LUYỆN RADAR (STAGE 1) TRÊN: {device}")
    print(f"-> File dữ liệu       : {csv_path.name} ({len(df)} chuỗi | Train={len(train_df)}, Val={len(val_df)})")
    print(f"-> Memmap Cache       : {'BẬT (' + str(resolved_cache) + ')' if train_dataset.use_memmap else 'TẮT (đọc PNG trực tiếp)'}")
    print(f"-> Số Epochs tối đa   : {epochs} (Patience: {patience}) | LR: {base_lr:.1e}")
    print(f"-> Checkpoint đầu ra  : {best_ckpt_path}")
    print("=" * 80)

    loader_extra = {}
    if num_workers > 0:
        loader_extra["persistent_workers"] = True
        loader_extra["prefetch_factor"] = 2

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, **loader_extra)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, **loader_extra)

    model = build_convnext_v3(
        num_classes=5,
        in_channels=12,
        pretrained_mode="in22k",
    ).to(device)

    criterion = FocalLoss(alpha=class_weights, gamma=2.0, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))
    early_stopper = CompositeEarlyStopping(patience=patience, min_delta=0.05, mode="harmonic")

    history = []
    start_time = time.time()
    best_preds = None
    best_targets = None

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        train_loss_t = torch.zeros((), device=device, dtype=torch.float64)
        train_correct_t = torch.zeros((), device=device, dtype=torch.int64)
        train_total = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (inputs, targets) in enumerate(train_loader, start=1):
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)

            with autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                scaled_loss = loss / accum_steps

            scaler.scale(scaled_loss).backward()
            if step % accum_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            train_loss_t += loss.detach().to(torch.float64) * inputs.size(0)
            train_correct_t += (outputs.argmax(dim=1) == targets).sum()
            train_total += targets.size(0)

            if step % 100 == 0 or step == len(train_loader):
                elapsed = time.time() - ep_start
                print(
                    f"\r   -> [Epoch {epoch:02d}/{epochs:02d}] Step {step:03d}/{len(train_loader)} "
                    f"({step/len(train_loader)*100:4.1f}%) | Tốc độ: {step/max(elapsed, 1e-6):.2f} batch/s",
                    end="",
                    flush=True,
                )

        scheduler.step()
        ep_train_loss = (train_loss_t / train_total).item()
        ep_train_acc = (train_correct_t.item() / train_total) * 100

        model.eval()
        val_loss_t = torch.zeros((), device=device, dtype=torch.float64)
        val_total = 0
        all_preds, all_targets = [], []

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                with autocast("cuda", enabled=(device.type == "cuda")):
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)

                val_loss_t += loss.detach().to(torch.float64) * inputs.size(0)
                val_total += targets.size(0)
                all_preds.append(outputs.argmax(dim=1).cpu())
                all_targets.append(targets.cpu())

        val_preds_arr = torch.cat(all_preds).numpy()
        val_targets_arr = torch.cat(all_targets).numpy()

        ep_val_loss = (val_loss_t / val_total).item()
        ep_val_acc = accuracy_score(val_targets_arr, val_preds_arr) * 100
        present_labels = sorted(np.unique(val_targets_arr).tolist())
        ep_val_f1 = f1_score(val_targets_arr, val_preds_arr, labels=present_labels, average="macro", zero_division=0) * 100
        ep_time = time.time() - ep_start

        is_best, current_score, status_msg = early_stopper.step(
            val_acc=ep_val_acc,
            val_f1=ep_val_f1,
            val_loss=ep_val_loss,
            epoch=epoch,
        )

        if is_best:
            torch.save(model.state_dict(), best_ckpt_path)
            best_preds = val_preds_arr
            best_targets = val_targets_arr

        history.append({
            "epoch": epoch,
            "train_loss": ep_train_loss,
            "train_acc": ep_train_acc,
            "val_loss": ep_val_loss,
            "val_acc": ep_val_acc,
            "val_f1": ep_val_f1,
            "harmonic_score": current_score,
            "time_sec": ep_time,
        })

        print("\r" + " " * 90 + "\r", end="")
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {ep_train_loss:.4f} | Train Acc: {ep_train_acc:5.2f}% | "
            f"Val Loss: {ep_val_loss:.4f} | Val Acc: {ep_val_acc:5.2f}% | "
            f"Val F1: {ep_val_f1:5.2f}% | Harmonic: {current_score:5.2f}% ({ep_time:.1f}s){status_msg}",
            flush=True,
        )

        if early_stopper.early_stop:
            print(f"\n-> [Early Stopping] Dừng sớm tại epoch {epoch} theo tiêu chí Harmonic.")
            break

    pd.DataFrame(history).to_csv(history_path, index=False)
    total_time = (time.time() - start_time) / 60
    print("\n" + "=" * 80)
    print(f"HOÀN THÀNH TIỀN HUẤN LUYỆN RADAR TRONG: {total_time:.1f} phút")
    print(f"-> Best Val Acc: {early_stopper.best_acc:.2f}% | Best Val Macro F1: {early_stopper.best_f1:.2f}% | Best Harmonic: {early_stopper.best_score:.2f}%")
    if best_targets is not None:
        present = sorted(np.unique(np.concatenate([best_targets, best_preds])).tolist())
        names = [CLASS_NAMES[i] for i in present]
        print("\nClassification Report trên tập Validation (best checkpoint):")
        print(classification_report(best_targets, best_preds, labels=present, target_names=names, digits=4, zero_division=0))
    print(f"-> File trọng số đã lưu: {best_ckpt_path}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tiền huấn luyện ConvNeXt-B trên dữ liệu radar NOAA NEXRAD V2")
    parser.add_argument("--metadata", type=str, default=None, help="Đường dẫn CSV metadata NEXRAD")
    parser.add_argument("--cache_dir", type=str, default=None, help="Thư mục memmap cache NEXRAD")
    parser.add_argument("--save_ckpt", type=str, default=None, help="Đường dẫn file checkpoint đầu ra")
    parser.add_argument("--horizon", type=str, default="2h", choices=["0h", "1h", "2h", "3h"], help="Mốc thời gian dự báo mục tiêu (mặc định: 2h)")
    parser.add_argument("--epochs", type=int, default=25, help="Số epochs tối đa")
    parser.add_argument("--patience", type=int, default=6, help="Patience dừng sớm")
    parser.add_argument("--lr", type=float, default=5e-5, help="Tốc độ học")
    parser.add_argument("--batch_size", type=int, default=12, help="Batch size")
    parser.add_argument("--accum_steps", type=int, default=3, help="Tích lũy gradient")
    parser.add_argument("--num_workers", type=int, default=0, help="Số worker đọc dữ liệu")
    args = parser.parse_args()

    pretrain_on_nexrad(
        metadata_csv=args.metadata,
        cache_dir=args.cache_dir,
        save_ckpt=args.save_ckpt,
        horizon=args.horizon,
        epochs=args.epochs,
        patience=args.patience,
        base_lr=args.lr,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        num_workers=args.num_workers,
    )
