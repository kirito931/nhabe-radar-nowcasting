"""
================================================================================
SRC_V3: ĐÁNH GIÁ TỔNG HỢP OUT-OF-FOLD (OOF) & VẼ MA TRẬN NHẦM LẪN V3
================================================================================
Mục đích:
- Tổng hợp toàn bộ kết quả dự đoán của 10 Folds từ quy trình huấn luyện V3.
- Tính toán chi tiết các chỉ số:
  * Overall Accuracy, Macro F1, Weighted F1, Harmonic Score.
  * Báo cáo phân loại chi tiết theo từng lớp (Clear, Light rain, Moderate rain,
    Heavy rain, Very heavy rain).
- Vẽ và lưu ma trận nhầm lẫn OOF: 'outputs/checkpoints_v3/confusion_matrix_v3_oof.png'.
- Đối chiếu hiệu năng giữa V2 (Accuracy-only Early Stopping) và V3 (Harmonic + Transfer).

CÁCH CHẠY:
----------
python src_v3/evaluate_v3.py
================================================================================
"""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# Thiết lập UTF-8 tránh lỗi console Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLASS_NAMES = ["Clear", "Light rain", "Moderate rain", "Heavy rain", "Very heavy rain"]


def evaluate_v3_oof(ckpt_dir: Path = None, num_folds: int = 10):
    if ckpt_dir is None:
        ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints_v3"

    print("=" * 80)
    print(f"[SRC_V3] ĐÁNH GIÁ TỔNG HỢP OUT-OF-FOLD (OOF) TỪ THƯ MỤC: {ckpt_dir}")
    print("=" * 80)

    all_targets = []
    all_probs = []
    fold_summaries = []

    for fold in range(num_folds):
        pred_file = ckpt_dir / f"val_preds_v3_fold_{fold}.npz"
        if not pred_file.exists():
            print(f"[Cảnh báo] Thiếu kết quả dự đoán của Fold {fold}: {pred_file.name}")
            continue

        data = np.load(pred_file)
        targets = data["val_targets"]
        probs = data["val_probs"]
        preds = np.argmax(probs, axis=1)

        f_acc = accuracy_score(targets, preds) * 100
        f_f1 = f1_score(targets, preds, average="macro") * 100
        f_harmonic = (2.0 * f_acc * f_f1) / (f_acc + f_f1 + 1e-8)

        fold_summaries.append({
            "Fold": f"Fold {fold}",
            "Samples": len(targets),
            "Accuracy": f"{f_acc:.2f}%",
            "Macro F1": f"{f_f1:.2f}%",
            "Harmonic": f"{f_harmonic:.2f}%"
        })

        all_targets.append(targets)
        all_probs.append(probs)

    if not all_targets:
        print("[Lỗi] Chưa có dữ liệu dự đoán nào để đánh giá.")
        return

    # In bảng tóm tắt từng fold
    df_folds = pd.DataFrame(fold_summaries)
    print("\nBẢNG TỔNG HỢP HIỆU NĂNG TỪNG FOLD (V3):")
    print(df_folds.to_string(index=False))

    # Ghép toàn bộ dự đoán Out-of-Fold
    oof_targets = np.concatenate(all_targets, axis=0)
    oof_probs = np.concatenate(all_probs, axis=0)
    oof_preds = np.argmax(oof_probs, axis=1)

    oof_acc = accuracy_score(oof_targets, oof_preds) * 100
    oof_macro_f1 = f1_score(oof_targets, oof_preds, average="macro") * 100
    oof_weighted_f1 = f1_score(oof_targets, oof_preds, average="weighted") * 100
    oof_harmonic = (2.0 * oof_acc * oof_macro_f1) / (oof_acc + oof_macro_f1 + 1e-8)

    print("\n" + "=" * 80)
    print("KẾT QUẢ ĐÁNH GIÁ OUT-OF-FOLD (OOF) TRÊN TOÀN BỘ TẬP DỮ LIỆU:")
    print(f"-> Tổng số mẫu kiểm định OOF : {len(oof_targets)}")
    print(f"-> Độ chính xác tổng thể (Acc) : {oof_acc:.2f}%")
    print(f"-> Macro F1-Score             : {oof_macro_f1:.2f}%")
    print(f"-> Weighted F1-Score          : {oof_weighted_f1:.2f}%")
    print(f"-> Harmonic Score (Acc & F1)  : {oof_harmonic:.2f}%")
    print("=" * 80)

    # Báo cáo phân loại chi tiết từng lớp
    print("\nBÁO CÁO PHÂN LOẠI CHI TIẾT THEO CÁC LỚP THỜI TIẾT:")
    report = classification_report(
        oof_targets,
        oof_preds,
        labels=[0, 1, 2, 3, 4],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    print(report)

    # Vẽ ma trận nhầm lẫn OOF
    cm = confusion_matrix(oof_targets, oof_preds, labels=[0, 1, 2, 3, 4])
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar=True,
        ax=ax
    )
    ax.set_title(f"V3 Out-of-Fold Confusion Matrix (Acc: {oof_acc:.2f}%, F1: {oof_macro_f1:.2f}%)", fontsize=12, pad=12)
    ax.set_xlabel("Nhãn Dự Đoán (Predicted)", fontsize=11, labelpad=8)
    ax.set_ylabel("Nhãn Thực Tế (Ground Truth)", fontsize=11, labelpad=8)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    cm_save_path = ckpt_dir / "confusion_matrix_v3_oof.png"
    plt.savefig(cm_save_path)
    plt.close(fig)
    print(f"-> Đã lưu biểu đồ Ma trận nhầm lẫn tại: {cm_save_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Đánh giá tổng hợp OOF cho V3")
    parser.add_argument("--ckpt_dir", type=str, default="outputs/checkpoints_v3", help="Thư mục chứa checkpoints OOF")
    parser.add_argument("--num_folds", type=int, default=10, help="Số fold cần đánh giá")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else PROJECT_ROOT / args.ckpt_dir
    evaluate_v3_oof(ckpt_dir=ckpt_path, num_folds=args.num_folds)

