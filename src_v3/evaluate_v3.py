"""Aggregate 10-fold OOF predictions, compute metrics, and plot confusion matrix."""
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

    print(f"[INFO] Evaluating OOF predictions from: {ckpt_dir} (num_folds={num_folds})")

    all_targets = []
    all_probs = []
    fold_summaries = []

    for fold in range(num_folds):
        pred_file = ckpt_dir / f"val_preds_v3_fold_{fold}.npz"
        if not pred_file.exists():
            print(f"[WARN] Missing fold {fold} predictions: {pred_file.name}")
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
        print("[ERR] No prediction files found for evaluation.")
        return

    if len(fold_summaries) < num_folds:
        print(f"[WARN] Partial evaluation: found {len(fold_summaries)}/{num_folds} folds.")

    df_folds = pd.DataFrame(fold_summaries)
    print("\nPer-fold metrics:")
    print(df_folds.to_string(index=False))

    oof_targets = np.concatenate(all_targets, axis=0)
    oof_probs = np.concatenate(all_probs, axis=0)
    oof_preds = np.argmax(oof_probs, axis=1)

    oof_acc = accuracy_score(oof_targets, oof_preds) * 100
    oof_macro_f1 = f1_score(oof_targets, oof_preds, average="macro") * 100
    oof_weighted_f1 = f1_score(oof_targets, oof_preds, average="weighted") * 100
    oof_harmonic = (2.0 * oof_acc * oof_macro_f1) / (oof_acc + oof_macro_f1 + 1e-8)

    print(f"\n[INFO] OOF summary ({len(fold_summaries)}/{num_folds} folds, N={len(oof_targets):,}):")
    print(f"  Accuracy    : {oof_acc:.2f}%")
    print(f"  Macro F1    : {oof_macro_f1:.2f}%")
    print(f"  Weighted F1 : {oof_weighted_f1:.2f}%")
    print(f"  Harmonic    : {oof_harmonic:.2f}%")

    print("\nClassification report:")
    report = classification_report(
        oof_targets,
        oof_preds,
        labels=[0, 1, 2, 3, 4],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    print(report)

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
    ax.set_title(f"Out-of-Fold Confusion Matrix (Acc: {oof_acc:.2f}%, F1: {oof_macro_f1:.2f}%)", fontsize=12, pad=12)
    ax.set_xlabel("Predicted", fontsize=11, labelpad=8)
    ax.set_ylabel("Ground Truth", fontsize=11, labelpad=8)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    cm_save_path = ckpt_dir / "confusion_matrix_v3_oof.png"
    plt.savefig(cm_save_path)
    plt.close(fig)
    print(f"[INFO] Saved confusion matrix: {cm_save_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Đánh giá tổng hợp OOF cho V3")
    parser.add_argument("--ckpt_dir", type=str, default="outputs/checkpoints_v3", help="Thư mục chứa checkpoints OOF")
    parser.add_argument("--num_folds", type=int, default=10, help="Số fold cần đánh giá")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else PROJECT_ROOT / args.ckpt_dir
    evaluate_v3_oof(ckpt_dir=ckpt_path, num_folds=args.num_folds)

