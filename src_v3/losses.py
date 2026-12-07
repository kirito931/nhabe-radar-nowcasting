"""Loss functions and class weighting utilities for imbalanced weather-state classification."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# Thiết lập mã hóa UTF-8 cho terminal Windows tránh lỗi UnicodeEncodeError cp1252
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def compute_class_weights(
    metadata_csv: str | Path = "outputs/metadata/dataset_2025-08.csv",
    horizon: str = "2h",
    method: str = "sqrt_inv",
    max_weight: float = 4.0
) -> torch.Tensor:
    """Compute normalized class weights from label frequencies in metadata_csv."""
    df = pd.read_csv(metadata_csv)
    col_name = f"label_{horizon}"
    
    if col_name not in df.columns:
        raise ValueError(f"Không tìm thấy cột nhãn {col_name} trong file {metadata_csv}!")
        
    label_map = {
        "Clear": 0,
        "Light rain": 1,
        "Moderate rain": 2,
        "Heavy rain": 3,
        "Very heavy rain": 4
    }
    
    # Đếm số lượng mẫu của từng lớp
    counts = np.zeros(5, dtype=np.float32)
    series = df[col_name].dropna()
    for label_str, class_id in label_map.items():
        counts[class_id] = (series == label_str).sum()
        
    # Xử lý an toàn nếu có lớp không xuất hiện mẫu nào
    counts = np.maximum(counts, 1.0)
    max_count = np.max(counts)
    
    if method == "sqrt_inv":
        # Làm mượt bằng căn bậc hai: w_c = sqrt(N_max / N_c)
        weights = np.sqrt(max_count / counts)
    elif method == "inv":
        # Nghịch đảo tuyến tính: w_c = N_max / N_c
        weights = max_count / counts
    else:
        weights = np.ones(5, dtype=np.float32)
        
    # Giới hạn ngưỡng trần clipping để bảo vệ độ ổn định khi huấn luyện
    weights = np.clip(weights, a_min=0.5, a_max=max_weight)
    
    # Chuẩn hóa sao cho trung bình cộng của các trọng số bằng 1.0
    weights = weights / np.mean(weights)
    
    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    return weight_tensor


class FocalLoss(nn.Module):
    """
    Weighted Focal Loss surrogate using weighted/smoothed CE inside modulation:
    ce_loss = CE(inputs, targets, weight=alpha, label_smoothing), p_t_hat = exp(-ce_loss),
    loss = (1 - p_t_hat)^gamma * ce_loss.
    """
    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
        reduction: str = "mean"
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Tham số:
            inputs: Logits dự đoán của mô hình, kích thước (Batch_Size, Num_Classes).
            targets: Nhãn thực tế, kích thước (Batch_Size,).
        """
        # Tính Cross Entropy có trọng số và label smoothing theo từng mẫu (không reduction)
        ce_loss = F.cross_entropy(
            inputs,
            targets,
            weight=self.alpha.to(inputs.device) if self.alpha is not None else None,
            label_smoothing=self.label_smoothing,
            reduction="none"
        )
        
        # Giá trị điều biến p_t_hat từ ce_loss (giữ nguyên tương thích với các checkpoint V3)
        p_t = torch.exp(-ce_loss)
        
        # Tính hệ số điều chế Focal: (1 - p_t)^gamma
        focal_factor = (1.0 - p_t) ** self.gamma
        
        # Focal Loss của từng mẫu
        focal_loss = focal_factor * ce_loss
        
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


if __name__ == "__main__":
    print("[INFO] Running loss function sanity check")
    weights = compute_class_weights(horizon="2h", method="sqrt_inv", max_weight=4.0)
    labels = ["Clear", "Light rain", "Moderate rain", "Heavy rain", "Very heavy rain"]

    for i, (lbl, w) in enumerate(zip(labels, weights.numpy())):
        print(f"  class {i} ({lbl:15s}): weight={w:.4f}")

    dummy_logits = torch.randn(4, 5, requires_grad=True)
    dummy_targets = torch.tensor([0, 1, 3, 3])

    criterion_weighted = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    loss_ce = criterion_weighted(dummy_logits, dummy_targets)
    loss_ce.backward()
    if torch.isfinite(loss_ce) and dummy_logits.grad is not None:
        print(f"[INFO] Weighted CE check passed: {loss_ce.item():.4f}")
    else:
        print(f"[ERR] Weighted CE check failed: {loss_ce.item():.4f}")

    criterion_focal = FocalLoss(alpha=weights, gamma=2.0, label_smoothing=0.1)
    loss_fl = criterion_focal(dummy_logits, dummy_targets)
    if torch.isfinite(loss_fl):
        print(f"[INFO] FocalLoss check passed: {loss_fl.item():.4f}")
    else:
        print(f"[ERR] FocalLoss check failed: {loss_fl.item():.4f}")
