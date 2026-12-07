"""Composite early stopping supporting harmonic mean (Acc & Macro F1), both_peak, acc, f1, and loss."""
from typing import Tuple, Dict, Any, Optional
import numpy as np


class CompositeEarlyStopping:
    """Early stopping monitor supporting 'harmonic', 'both_peak', 'acc', 'f1', and 'loss'."""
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
        """Compute harmonic mean of Accuracy and Macro F1."""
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
        """Evaluate one validation epoch and return (is_best, score, status_msg)."""
        harmonic_score = self.compute_harmonic_score(val_acc, val_f1)
        is_best = False
        current_score = harmonic_score

        if self.mode == "harmonic":
            current_score = harmonic_score
            qualifies = (val_acc >= self.min_acc_threshold) and (val_f1 >= self.min_f1_threshold)

            if current_score > self.best_score + self.min_delta and qualifies:
                self.best_score = current_score
                self.best_acc = val_acc
                self.best_f1 = val_f1
                self.best_epoch = epoch
                self.counter = 0
                is_best = True
                msg = f" [best: {current_score:.2f}%]"
            else:
                self.counter += 1
                msg = f" (patience {self.counter}/{self.patience})"

        elif self.mode == "both_peak":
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
                msg = f" [best: Acc={val_acc:.2f}%, F1={val_f1:.2f}%]"
            else:
                self.counter += 1
                msg = f" (patience {self.counter}/{self.patience})"

        elif self.mode == "f1":
            current_score = val_f1
            if current_score > self.best_score + self.min_delta:
                self.best_score = current_score
                self.best_acc = val_acc
                self.best_f1 = val_f1
                self.best_epoch = epoch
                self.counter = 0
                is_best = True
                msg = f" [best: {current_score:.2f}%]"
            else:
                self.counter += 1
                msg = f" (patience {self.counter}/{self.patience})"

        elif self.mode == "acc":
            current_score = val_acc
            if current_score > self.best_score + self.min_delta:
                self.best_score = current_score
                self.best_acc = val_acc
                self.best_f1 = val_f1
                self.best_epoch = epoch
                self.counter = 0
                is_best = True
                msg = f" [best: {current_score:.2f}%]"
            else:
                self.counter += 1
                msg = f" (patience {self.counter}/{self.patience})"

        elif self.mode == "loss":
            current_score = val_loss
            if current_score < self.best_score - self.min_delta:
                self.best_score = current_score
                self.best_acc = val_acc
                self.best_f1 = val_f1
                self.best_epoch = epoch
                self.counter = 0
                is_best = True
                msg = f" [best: {current_score:.4f}]"
            else:
                self.counter += 1
                msg = f" (patience {self.counter}/{self.patience})"
        else:
            raise ValueError(f"Unsupported early stopping mode: {self.mode}")

        if self.counter >= self.patience:
            self.early_stop = True

        return is_best, current_score, msg

