"""
================================================================================
SRC_V3: TIÊU CHÍ DỪNG KẾT HỢP (HARMONIC & COMPOSITE EARLY STOPPING)
================================================================================
Mục đích:
- Khắc phục triệt để hiện tượng mô hình đạt Accuracy cao (ví dụ > 85%) nhưng Macro F1
  bị suy giảm nghiêm trọng do mô hình hy sinh các lớp dông bão cực đoan hiếm gặp.
- Cung cấp các tiêu chí dừng và lưu checkpoint tiên tiến:
  1. 'harmonic' (Khuyến nghị): Điểm trung bình điều hòa giữa Accuracy và Macro F1:
     Score = (2 * Accuracy * Macro_F1) / (Accuracy + Macro_F1 + epsilon)
     -> Buộc mô hình phải cân bằng tối ưu giữa việc đoán đúng số lượng lớn mẫu phổ thông
        và bảo vệ độ nhạy (Recall) của các lớp dông bão nguy hiểm.
  2. 'both_peak' (Đồng thời đạt đỉnh): Chỉ lưu checkpoint khi cả Accuracy và Macro F1
     cùng đạt mức tối ưu (không đánh đổi một trong hai chỉ số).
  3. 'acc', 'f1', 'loss': Các chế độ đơn biến tương thích ngược.
================================================================================
"""
from typing import Tuple, Dict, Any, Optional
import numpy as np


class CompositeEarlyStopping:
    """
    Tiêu chuẩn dừng sớm kết hợp (Composite / Harmonic Early Stopping).
    
    Tham số:
        patience: Số epochs kiên nhẫn chờ đợi trước khi kích hoạt dừng sớm.
        min_delta: Ngưỡng cải thiện tối thiểu để được tính là bước tiến hợp lệ.
        mode: Tiêu chí tối ưu hóa ('harmonic', 'both_peak', 'acc', 'f1', 'loss').
        min_acc_threshold: Ngưỡng Accuracy sàn (mô hình bắt buộc phải đạt trên mức này
                           mới kích hoạt lưu checkpoint).
        min_f1_threshold: Ngưỡng Macro F1 sàn.
    """
    def __init__(
        self,
        patience: int = 8,
        min_delta: float = 0.05,
        mode: str = "harmonic",
        min_acc_threshold: float = 0.0,
        min_f1_threshold: float = 0.0
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode.lower()
        self.min_acc_threshold = min_acc_threshold
        self.min_f1_threshold = min_f1_threshold

        self.counter = 0
        self.best_score = -float('inf') if self.mode != "loss" else float('inf')
        self.best_acc = 0.0
        self.best_f1 = 0.0
        self.best_epoch = 0
        self.early_stop = False

    @staticmethod
    def compute_harmonic_score(acc: float, f1: float, eps: float = 1e-8) -> float:
        """
        Tính điểm trung bình điều hòa (Harmonic Mean) giữa Accuracy và Macro F1:
        Score = 2 * (Acc * F1) / (Acc + F1)
        """
        if acc <= 0 or f1 <= 0:
            return 0.0
        return (2.0 * acc * f1) / (acc + f1 + eps)

    def step(
        self,
        val_acc: float,
        val_f1: float,
        val_loss: float = 0.0,
        epoch: int = 1
    ) -> Tuple[bool, float, str]:
        """
        Thực hiện đánh giá 1 epoch kiểm định.
        
        Trả về:
            is_best (bool): True nếu epoch này là tốt nhất và cần lưu checkpoint.
            current_score (float): Điểm số của epoch hiện tại theo chế độ chọn.
            status_message (str): Thông điệp mô tả chi tiết trạng thái.
        """
        harmonic_score = self.compute_harmonic_score(val_acc, val_f1)
        is_best = False
        current_score = harmonic_score

        if self.mode == "harmonic":
            current_score = harmonic_score
            # Kiểm tra ngưỡng sàn để tránh các epoch đầu chỉ số ảo
            qualifies = (val_acc >= self.min_acc_threshold) and (val_f1 >= self.min_f1_threshold)

            if current_score > self.best_score + self.min_delta and qualifies:
                self.best_score = current_score
                self.best_acc = val_acc
                self.best_f1 = val_f1
                self.best_epoch = epoch
                self.counter = 0
                is_best = True
                msg = f" [BEST HARMONIC SAVED: {current_score:.2f}% (Acc: {val_acc:.2f}%, F1: {val_f1:.2f}%)]"
            else:
                self.counter += 1
                msg = f" (Patience: {self.counter}/{self.patience} | Best Harmonic: {self.best_score:.2f}%)"

        elif self.mode == "both_peak":
            # Chỉ coi là best khi Acc và F1 cùng đồng thời không sụt giảm và có ít nhất 1 chỉ số lập kỷ lục
            current_score = harmonic_score
            acc_improved = val_acc >= self.best_acc + self.min_delta
            f1_improved = val_f1 >= self.best_f1 + self.min_delta
            acc_not_worse = val_acc >= self.best_acc - 0.5
            f1_not_worse = val_f1 >= self.best_f1 - 0.5

            if (acc_improved and f1_not_worse) or (f1_improved and acc_not_worse):
                self.best_score = current_score
                self.best_acc = val_acc
                self.best_f1 = val_f1
                self.best_epoch = epoch
                self.counter = 0
                is_best = True
                msg = f" [BOTH PEAK SAVED: Acc {val_acc:.2f}% & F1 {val_f1:.2f}%]"
            else:
                self.counter += 1
                msg = f" (Patience: {self.counter}/{self.patience})"

        elif self.mode == "f1":
            current_score = val_f1
            if current_score > self.best_score + self.min_delta:
                self.best_score = current_score
                self.best_acc = val_acc
                self.best_f1 = val_f1
                self.best_epoch = epoch
                self.counter = 0
                is_best = True
                msg = f" [BEST F1 SAVED: {current_score:.2f}%]"
            else:
                self.counter += 1
                msg = f" (Patience: {self.counter}/{self.patience})"

        elif self.mode == "acc":
            current_score = val_acc
            if current_score > self.best_score + self.min_delta:
                self.best_score = current_score
                self.best_acc = val_acc
                self.best_f1 = val_f1
                self.best_epoch = epoch
                self.counter = 0
                is_best = True
                msg = f" [BEST ACC SAVED: {current_score:.2f}%]"
            else:
                self.counter += 1
                msg = f" (Patience: {self.counter}/{self.patience})"

        elif self.mode == "loss":
            current_score = val_loss
            if current_score < self.best_score - self.min_delta:
                self.best_score = current_score
                self.best_acc = val_acc
                self.best_f1 = val_f1
                self.best_epoch = epoch
                self.counter = 0
                is_best = True
                msg = f" [BEST LOSS SAVED: {current_score:.4f}]"
            else:
                self.counter += 1
                msg = f" (Patience: {self.counter}/{self.patience})"
        else:
            raise ValueError(f"Chế độ early stopping không hợp lệ: {self.mode}")

        if self.counter >= self.patience:
            self.early_stop = True

        return is_best, current_score, msg

