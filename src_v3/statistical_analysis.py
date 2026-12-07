"""Post-hoc statistical testing, probability calibration, and temporal PFI for OOF results."""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

# Thiết lập UTF-8 cho Windows console
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src_v3"))

CLASS_NAMES = ["Clear", "Light rain", "Moderate rain", "Heavy rain", "Very heavy rain"]
CLASS_NAMES_VI = ["Không mưa", "Mưa nhẹ", "Mưa vừa", "Mưa to", "Mưa rất to"]


# Align 1-to-1 OOF predictions between models
def load_oof_aligned(ckpt_dir: Path) -> Dict:
    fold_ids_list, idx_list, t_list, probs_list = [], [], [], []
    fold_metrics = []
    total_sec = 0.0
    total_eps = 0

    for f in range(10):
        npz_path = ckpt_dir / f"val_preds_v3_fold_{f}.npz"
        csv_path = ckpt_dir / f"history_v3_fold_{f}.csv"
        if not npz_path.exists():
            raise FileNotFoundError(f"Thiếu file dự đoán: {npz_path}")
        d = np.load(npz_path)
        idx = d["val_indices"].astype(np.int64)
        t = d["val_targets"].astype(np.int64)
        probs = d["val_probs"].astype(np.float64)
        preds = np.argmax(probs, axis=1)

        acc = accuracy_score(t, preds) * 100.0
        wf1 = f1_score(t, preds, average="weighted", zero_division=0) * 100.0
        mf1_5 = f1_score(t, preds, average="macro", zero_division=0) * 100.0
        f1_per_cls = f1_score(t, preds, labels=[0, 1, 2, 3, 4], average=None, zero_division=0)
        mf1_4 = float(np.mean(f1_per_cls[:4]) * 100.0)

        best_ep, tot_ep = -1, -1
        if csv_path.exists():
            hdf = pd.read_csv(csv_path)
            best_h = -float("inf")
            for _, r in hdf.iterrows():
                if float(r["val_harmonic"]) > best_h + 0.05:
                    best_h = float(r["val_harmonic"])
                    best_ep = int(r["epoch"])
            tot_ep = len(hdf)
            total_sec += float(hdf["time_sec"].sum())
            total_eps += tot_ep

        fold_metrics.append({
            "fold": f, "n": int(len(t)), "best_ep": best_ep, "tot_ep": tot_ep,
            "acc": acc, "weighted_f1": wf1, "macro_f1_4": mf1_4, "macro_f1_5": mf1_5
        })
        fold_ids_list.append(np.full(len(t), f, dtype=np.int64))
        idx_list.append(idx)
        t_list.append(t)
        probs_list.append(probs)

    idx_all = np.concatenate(idx_list)
    order = np.argsort(idx_all)
    probs_all = np.concatenate(probs_list)[order]
    t_all = np.concatenate(t_list)[order]
    fids_all = np.concatenate(fold_ids_list)[order]
    idx_sorted = idx_all[order]

    return {
        "indices": idx_sorted,
        "targets": t_all,
        "probs": probs_all,
        "preds": np.argmax(probs_all, axis=1),
        "fold_ids": fids_all,
        "fold_metrics": fold_metrics,
        "total_hours": total_sec / 3600.0,
        "total_epochs": total_eps,
    }


# Module 1: Paired Bootstrap (multinomial), McNemar, and paired fold tests
def _metrics_from_cm_batch(cm: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Tính vectorized toàn bộ các chỉ số phân loại & khí tượng từ lô ma trận nhầm lẫn
    cm có kích thước (B, 5, 5), trong đó trục 1 là true label, trục 2 là pred label.
    """
    B = cm.shape[0]
    N = cm.sum(axis=(1, 2)).astype(np.float64)
    tp = np.diagonal(cm, axis1=1, axis2=2).astype(np.float64)  # (B, 5)
    support = cm.sum(axis=2).astype(np.float64)                 # (B, 5)
    pred_cnt = cm.sum(axis=1).astype(np.float64)                # (B, 5)

    acc = tp.sum(axis=1) / np.maximum(N, 1.0) * 100.0
    denom_f1 = support + pred_cnt
    f1_cls = np.where(denom_f1 > 0, 2.0 * tp / np.maximum(denom_f1, 1.0), 0.0) * 100.0

    wf1 = (f1_cls * support).sum(axis=1) / np.maximum(N, 1.0)
    mf1_4 = f1_cls[:, :4].mean(axis=1)
    mf1_5 = f1_cls.mean(axis=1)

    out = {
        "Accuracy": acc,
        "Weighted_F1": wf1,
        "Macro_F1_4cls": mf1_4,
        "Macro_F1_5cls": mf1_5,
        "F1_Clear": f1_cls[:, 0],
        "F1_Light": f1_cls[:, 1],
        "F1_Moderate": f1_cls[:, 2],
        "F1_Heavy": f1_cls[:, 3],
        "F1_VeryHeavy": f1_cls[:, 4],
    }

    # Chỉ số nghiệp vụ khí tượng tại 2 ngưỡng quan trọng: Moderate+ (>=2) và Heavy+ (>=3)
    for prefix, th in [("Mod+", 2), ("Heavy+", 3)]:
        h = cm[:, th:, th:].sum(axis=(1, 2)).astype(np.float64)
        m = cm[:, th:, :th].sum(axis=(1, 2)).astype(np.float64)
        fa = cm[:, :th, th:].sum(axis=(1, 2)).astype(np.float64)
        cn = cm[:, :th, :th].sum(axis=(1, 2)).astype(np.float64)

        pod = np.where(h + m > 0, h / np.maximum(h + m, 1.0), 0.0) * 100.0
        far = np.where(h + fa > 0, fa / np.maximum(h + fa, 1.0), 0.0) * 100.0
        csi = np.where(h + m + fa > 0, h / np.maximum(h + m + fa, 1.0), 0.0) * 100.0

        hr = (h + m) * (h + fa) / np.maximum(N, 1.0)
        ets_den = h + m + fa - hr
        ets = np.where(ets_den > 0, (h - hr) / np.maximum(ets_den, 1e-12), 0.0) * 100.0

        ec = ((h + m) * (h + fa) + (cn + m) * (cn + fa)) / np.maximum(N, 1.0)
        hss_den = N - ec
        hss = np.where(hss_den > 0, (h + cn - ec) / np.maximum(hss_den, 1e-12), 0.0)

        out[f"{prefix}_POD"] = pod
        out[f"{prefix}_FAR"] = far
        out[f"{prefix}_CSI"] = csi
        out[f"{prefix}_ETS"] = ets
        out[f"{prefix}_HSS"] = hss

    return out


def run_paired_bootstrap(
    y_true: np.ndarray,
    preds_nex: np.ndarray,
    preds_in: np.ndarray,
    probs_nex: np.ndarray,
    probs_in: np.ndarray,
    fold_df_nex: pd.DataFrame,
    fold_df_in: pd.DataFrame,
    B: int = 10000,
    B_auc: int = 5000,
    seed: int = 42,
) -> Tuple[Dict, Dict[str, np.ndarray]]:
    print(f"\n[INFO] Paired bootstrap (B={B:,}, N={len(y_true):,})")

    N = len(y_true)
    rng = np.random.default_rng(seed)

    # Joint-cell multinomial paired bootstrap over 5x5x5 outcome combinations
    cell_id = y_true * 25 + preds_nex * 5 + preds_in
    cell_counts = np.bincount(cell_id, minlength=125)
    cell_probs = cell_counts / float(N)

    cm_obs_nex = cell_counts.reshape(5, 5, 5).sum(axis=2)[None, :, :]
    cm_obs_in = cell_counts.reshape(5, 5, 5).sum(axis=1)[None, :, :]
    obs_nex = _metrics_from_cm_batch(cm_obs_nex)
    obs_in = _metrics_from_cm_batch(cm_obs_in)

    draws = rng.multinomial(N, cell_probs, size=B)  # (B, 125)
    draws_3d = draws.reshape(B, 5, 5, 5)
    cm_boot_nex = draws_3d.sum(axis=3)  # (B, 5, 5)
    cm_boot_in = draws_3d.sum(axis=2)   # (B, 5, 5)

    boot_nex = _metrics_from_cm_batch(cm_boot_nex)
    boot_in = _metrics_from_cm_batch(cm_boot_in)

    bootstrap_summary = {}
    boot_diffs = {}

    for key in obs_nex.keys():
        v_nx = float(obs_nex[key][0])
        v_in = float(obs_in[key][0])
        diff_obs = v_nx - v_in
        diffs = boot_nex[key] - boot_in[key]
        boot_diffs[key] = diffs

        ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
        se = float(np.std(diffs, ddof=1))

        # Với FAR, nhỏ hơn là tốt hơn; các chỉ số khác lớn hơn là tốt hơn
        if "FAR" in key:
            p_one = float((np.sum(diffs >= 0.0) + 1) / (B + 1))
        else:
            p_one = float((np.sum(diffs <= 0.0) + 1) / (B + 1))
        p_two = min(1.0, 2.0 * min(
            float((np.sum(diffs <= 0.0) + 1) / (B + 1)),
            float((np.sum(diffs >= 0.0) + 1) / (B + 1)),
        ))

        bootstrap_summary[key] = {
            "in22k": v_in,
            "nexrad": v_nx,
            "diff": diff_obs,
            "se_boot": se,
            "ci95_low": float(ci_lo),
            "ci95_high": float(ci_hi),
            "p_one_sided": p_one,
            "p_two_sided": p_two,
        }

    # Stratified paired bootstrap for ROC-AUC on Very heavy rain class
    pos_idx = np.where(y_true == 4)[0]
    neg_idx = np.where(y_true != 4)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    p4_nex_pos, p4_nex_neg = probs_nex[pos_idx, 4], probs_nex[neg_idx, 4]
    p4_in_pos, p4_in_neg = probs_in[pos_idx, 4], probs_in[neg_idx, 4]

    auc_obs_nex = float(roc_auc_score((y_true == 4).astype(int), probs_nex[:, 4]))
    auc_obs_in = float(roc_auc_score((y_true == 4).astype(int), probs_in[:, 4]))

    # Stratified resampling preserves positive/negative counts
    auc_diffs = np.empty(B_auc, dtype=np.float64)
    # Vectorized chunked exact Mann-Whitney U
    for b in range(B_auc):
        pi = rng.integers(0, n_pos, size=n_pos)
        ni = rng.integers(0, n_neg, size=n_neg)
        # Dùng rank nhanh qua searchsorted trên mảng neg đã sắp xếp
        neg_nx = np.sort(p4_nex_neg[ni])
        pos_nx = p4_nex_pos[pi]
        auc_nx = (np.searchsorted(neg_nx, pos_nx, side="left") + np.searchsorted(neg_nx, pos_nx, side="right")).sum() / (2.0 * n_pos * n_neg)

        neg_in = np.sort(p4_in_neg[ni])
        pos_in = p4_in_pos[pi]
        auc_in = (np.searchsorted(neg_in, pos_in, side="left") + np.searchsorted(neg_in, pos_in, side="right")).sum() / (2.0 * n_pos * n_neg)
        auc_diffs[b] = auc_nx - auc_in

    ci_lo_a, ci_hi_a = np.percentile(auc_diffs, [2.5, 97.5])
    p_one_a = float((np.sum(auc_diffs <= 0.0) + 1) / (B_auc + 1))
    p_two_a = min(1.0, 2.0 * min(p_one_a, float((np.sum(auc_diffs >= 0.0) + 1) / (B_auc + 1))))
    boot_diffs["ROC_AUC_VeryHeavy"] = auc_diffs
    bootstrap_summary["ROC_AUC_VeryHeavy"] = {
        "in22k": auc_obs_in,
        "nexrad": auc_obs_nex,
        "diff": auc_obs_nex - auc_obs_in,
        "se_boot": float(np.std(auc_diffs, ddof=1)),
        "ci95_low": float(ci_lo_a),
        "ci95_high": float(ci_hi_a),
        "p_one_sided": p_one_a,
        "p_two_sided": p_two_a,
    }

    # 3. Kiểm định McNemar (b: NEXRAD đúng & IN22k sai; c: NEXRAD sai & IN22k đúng)
    nex_ok = (preds_nex == y_true)
    in_ok = (preds_in == y_true)
    n11 = int(np.sum(nex_ok & in_ok))
    n10 = int(np.sum(nex_ok & (~in_ok)))  # b: NEXRAD thắng
    n01 = int(np.sum((~nex_ok) & in_ok))  # c: IN22k thắng
    n00 = int(np.sum((~nex_ok) & (~in_ok)))
    chi2_mcnemar = ((abs(n10 - n01) - 1.0) ** 2) / max(n10 + n01, 1)
    p_mcnemar = float(stats.chi2.sf(chi2_mcnemar, df=1))

    # 4. Kiểm định bắt cặp theo 10 Folds (Paired t-test & Wilcoxon signed-rank)
    acc_diff_f = fold_df_nex["acc"].to_numpy() - fold_df_in["acc"].to_numpy()
    wf1_diff_f = fold_df_nex["weighted_f1"].to_numpy() - fold_df_in["weighted_f1"].to_numpy()
    t_acc, p_t_acc = stats.ttest_rel(fold_df_nex["acc"], fold_df_in["acc"])
    w_acc, p_w_acc = stats.wilcoxon(acc_diff_f, alternative="greater")
    _, p_w_acc_2s = stats.wilcoxon(acc_diff_f, alternative="two-sided")
    t_wf1, p_t_wf1 = stats.ttest_rel(fold_df_nex["weighted_f1"], fold_df_in["weighted_f1"])
    w_wf1, p_w_wf1 = stats.wilcoxon(wf1_diff_f, alternative="greater")
    _, p_w_wf1_2s = stats.wilcoxon(wf1_diff_f, alternative="two-sided")

    print(f"{'Metric':<20} | {'IN22k':>8} | {'NEXRAD':>8} | {'Delta':>8} | {'95% Bootstrap CI':>21} | {'p (2-sided)':>11}")
    print("-" * 92)
    for k, v in bootstrap_summary.items():
        if k in ("Heavy+_HSS", "Mod+_HSS", "ROC_AUC_VeryHeavy"):
            print(f"{k:<20} | {v['in22k']:>8.4f} | {v['nexrad']:>8.4f} | {v['diff']:>+8.4f} | [{v['ci95_low']:>+8.4f}, {v['ci95_high']:>+8.4f}] | {v['p_two_sided']:>11.2e}")
        else:
            print(f"{k:<20} | {v['in22k']:>7.2f}% | {v['nexrad']:>7.2f}% | {v['diff']:>+7.2f}% | [{v['ci95_low']:>+7.2f}%, {v['ci95_high']:>+7.2f}%] | {v['p_two_sided']:>11.2e}")

    n_folds = len(acc_diff_f)
    wins = int(np.sum(acc_diff_f > 0))
    losses = int(np.sum(acc_diff_f < 0))
    ties = n_folds - wins - losses

    if p_mcnemar < 0.05:
        if n10 > n01:
            mc_summary = "NEXRAD > IN22k (p < 0.05)"
        elif n01 > n10:
            mc_summary = "IN22k > NEXRAD (p < 0.05)"
        else:
            mc_summary = "tied (p < 0.05)"
    else:
        mc_summary = "not significant (p >= 0.05)"

    if p_t_acc < 0.05:
        t_acc_summary = "NEXRAD > IN22k" if t_acc > 0 else "IN22k > NEXRAD"
    else:
        t_acc_summary = "not significant"

    if p_t_wf1 < 0.05:
        t_wf1_summary = "NEXRAD > IN22k" if t_wf1 > 0 else "IN22k > NEXRAD"
    else:
        t_wf1_summary = "not significant"

    print(f"\n[INFO] McNemar: n10={n10:,}, n01={n01:,}, chi2={chi2_mcnemar:.2f}, p={p_mcnemar:.3e} ({mc_summary})")
    print(f"[INFO] Fold comparison (Acc): NEXRAD wins={wins}/{n_folds}, losses={losses}/{n_folds}, ties={ties}/{n_folds}")
    print(f"[INFO] Paired t-test (Acc): t={t_acc:.4f}, p={p_t_acc:.3e} ({t_acc_summary}) | Wilcoxon (1-sided) p={p_w_acc:.4e}")
    print(f"[INFO] Paired t-test (WF1): t={t_wf1:.4f}, p={p_t_wf1:.3e} ({t_wf1_summary}) | Wilcoxon (1-sided) p={p_w_wf1:.4e}")

    res = {
        "B": B,
        "B_auc": B_auc,
        "bootstrap": bootstrap_summary,
        "mcnemar": {"n11": n11, "n10_nex_win": n10, "n01_in_win": n01, "n00": n00, "chi2": float(chi2_mcnemar), "p_value": p_mcnemar},
        "fold_tests": {
            "acc_t": float(t_acc), "acc_p_t": float(p_t_acc),
            "acc_p_wilcoxon_1sided": float(p_w_acc), "acc_p_wilcoxon_2sided": float(p_w_acc_2s),
            "wf1_t": float(t_wf1), "wf1_p_t": float(p_t_wf1),
            "wf1_p_wilcoxon_1sided": float(p_w_wf1), "wf1_p_wilcoxon_2sided": float(p_w_wf1_2s),
            "wins_out_of_10": int(np.sum(acc_diff_f > 0)),
        },
    }
    return res, boot_diffs


# Module 2: Probability calibration (Nested OOF Temperature Scaling)
def _softmax_scaled(log_probs: np.ndarray, T: float) -> np.ndarray:
    z = log_probs / T
    z = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=1, keepdims=True)


def compute_calibration_metrics(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> Dict:
    N, C = probs.shape
    p_clip = np.clip(probs, 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_clip[np.arange(N), y_true])))

    # Multi-class Brier Score: mean over samples of sum_c (p_c - y_c)^2
    y_onehot = np.zeros((N, C), dtype=np.float64)
    y_onehot[np.arange(N), y_true] = 1.0
    brier_multi = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))

    # Top-label ECE & MCE (15 equal-width bins)
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc_vec = (preds == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_top = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_c = float(np.mean(conf[mask]))
            avg_a = float(np.mean(acc_vec[mask]))
            gap = abs(avg_a - avg_c)
            ece += (cnt / N) * gap
            mce = max(mce, gap)
            bins_top.append({"bin_center": (lo + hi) / 2, "avg_conf": avg_c, "avg_acc": avg_a, "count": cnt})

    # Binary Heavy+ (>= 47.5 dBZ: classes 3 & 4) Calibration
    p_heavy = probs[:, 3] + probs[:, 4]
    y_heavy = (y_true >= 3).astype(np.float64)
    brier_heavy = float(np.mean((p_heavy - y_heavy) ** 2))
    ece_heavy = 0.0
    bins_heavy = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (p_heavy > lo) & (p_heavy <= hi) if i > 0 else (p_heavy >= lo) & (p_heavy <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_p = float(np.mean(p_heavy[mask]))
            avg_y = float(np.mean(y_heavy[mask]))
            ece_heavy += (cnt / N) * abs(avg_y - avg_p)
            bins_heavy.append({"bin_center": (lo + hi) / 2, "avg_prob": avg_p, "emp_freq": avg_y, "count": cnt})

    return {
        "nll": nll,
        "brier_multi": brier_multi,
        "ece_top": float(ece * 100.0),       # %
        "mce_top": float(mce * 100.0),       # %
        "mean_conf": float(np.mean(conf) * 100.0),
        "accuracy": float(np.mean(acc_vec) * 100.0),
        "brier_heavy": brier_heavy,
        "ece_heavy": float(ece_heavy * 100.0),  # %
        "bins_top": bins_top,
        "bins_heavy": bins_heavy,
    }


def fit_temperature_nested_oof(probs: np.ndarray, y_true: np.ndarray, fold_ids: np.ndarray) -> Tuple[np.ndarray, List[float], float]:
    """Fit temperature T_k per fold via L-BFGS-B on the remaining 9 folds."""
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    cal_probs = np.zeros_like(probs)
    temps = []

    def nll_obj(t_arr, lp, yt):
        T = float(t_arr[0])
        z = lp / T
        z_max = np.max(z, axis=1, keepdims=True)
        lse = z_max[:, 0] + np.log(np.sum(np.exp(z - z_max), axis=1))
        return float(-np.mean(z[np.arange(len(yt)), yt] - lse))

    for f in range(10):
        tr_mask = (fold_ids != f)
        va_mask = (fold_ids == f)
        res = optimize.minimize(
            nll_obj, x0=[1.0], args=(log_p[tr_mask], y_true[tr_mask]),
            method="L-BFGS-B", bounds=[(0.1, 10.0)]
        )
        T_k = float(res.x[0])
        temps.append(T_k)
        cal_probs[va_mask] = _softmax_scaled(log_p[va_mask], T_k)

    # Global optimal T (tham khảo)
    res_g = optimize.minimize(
        nll_obj, x0=[1.0], args=(log_p, y_true),
        method="L-BFGS-B", bounds=[(0.1, 10.0)]
    )
    return cal_probs, temps, float(res_g.x[0])


def run_calibration_analysis(nex: Dict, in22k: Dict) -> Tuple[Dict, Dict]:
    print("\n[INFO] Calibration (Nested OOF Temperature Scaling, L-BFGS-B)")

    results = {}
    plot_payload = {}
    for name, data in [("ImageNet-22k", in22k), ("NEXRAD", nex)]:
        raw_m = compute_calibration_metrics(data["probs"], data["targets"])
        cal_probs, temps, T_global = fit_temperature_nested_oof(data["probs"], data["targets"], data["fold_ids"])
        cal_m = compute_calibration_metrics(cal_probs, data["targets"])

        # Temperature scaling preserves argmax
        assert np.array_equal(np.argmax(cal_probs, axis=1), data["preds"]), "Argmax mismatch after scaling"

        results[name] = {
            "T_mean": float(np.mean(temps)),
            "T_std": float(np.std(temps, ddof=1)),
            "T_global": T_global,
            "T_per_fold": temps,
            "before": {k: v for k, v in raw_m.items() if not k.startswith("bins_")},
            "after": {k: v for k, v in cal_m.items() if not k.startswith("bins_")},
        }
        plot_payload[name] = {"before": raw_m, "after": cal_m, "T_mean": float(np.mean(temps))}

        ece_delta = cal_m["ece_top"] - raw_m["ece_top"]
        if ece_delta < 0:
            ece_dir = f"decreased {-ece_delta:.2f}%"
        elif ece_delta > 0:
            ece_dir = f"increased {ece_delta:.2f}%"
        else:
            ece_dir = "unchanged"

        heavy_delta = cal_m["ece_heavy"] - raw_m["ece_heavy"]
        if heavy_delta < 0:
            heavy_dir = f"decreased {-heavy_delta:.2f}%"
        elif heavy_delta > 0:
            heavy_dir = f"increased {heavy_delta:.2f}%"
        else:
            heavy_dir = "unchanged"

        print(f"\n[{name}] T*={np.mean(temps):.4f} +/- {np.std(temps, ddof=1):.4f} (global T={T_global:.4f})")
        print(f"  NLL          : {raw_m['nll']:.4f} -> {cal_m['nll']:.4f} ({cal_m['nll']-raw_m['nll']:+.4f})")
        print(f"  Brier (5-cls): {raw_m['brier_multi']:.4f} -> {cal_m['brier_multi']:.4f} ({cal_m['brier_multi']-raw_m['brier_multi']:+.4f})")
        print(f"  Top-label ECE: {raw_m['ece_top']:.2f}% -> {cal_m['ece_top']:.2f}% ({ece_dir})")
        print(f"  Mean Conf/Acc: {raw_m['mean_conf']:.2f}% / {raw_m['accuracy']:.2f}% -> {cal_m['mean_conf']:.2f}% / {cal_m['accuracy']:.2f}%")
        print(f"  Heavy+ Brier : {raw_m['brier_heavy']:.4f} -> {cal_m['brier_heavy']:.4f} | Heavy+ ECE: {raw_m['ece_heavy']:.2f}% -> {cal_m['ece_heavy']:.2f}% ({heavy_dir})")

    return results, plot_payload


# Module 3: Temporal Permutation Feature Importance (PFI)
def run_temporal_pfi(
    folds: List[int],
    n_repeats: int = 3,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict:
    import torch
    from model_v3 import build_convnext_v3
    from radar_dataset_v3 import get_v3_kfold_loaders, RADAR_MEAN, RADAR_STD

    print(f"\n[INFO] Temporal PFI (folds={folds}, repeats={n_repeats})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # Các kịch bản hoán vị:
    # - 4 khung hình đơn lẻ: t0 (0', LR), t3 (+3', SR), t10 (+10', LR), t13 (+13', SR)
    # - 2 nhóm nửa đầu vs nửa sau: {t0, t3} vs {t10, t13}
    # - Phá hủy toàn bộ quá khứ, chỉ giữ 1 khung hình gần nhất t13: {t0, t3, t10}
    scenarios = [
        ("t0 (0', LR)", [0]),
        ("t3 (+3', SR)", [1]),
        ("t10 (+10', LR)", [2]),
        ("t13 (+13', SR)", [3]),
        ("Quá khứ sớm {t0, t3}", [0, 1]),
        ("Cận hiện tại {t10, t13}", [2, 3]),
        ("Xáo trộn 3 khung quá khứ {t0,t3,t10}\n(Chỉ giữ t13)", [0, 1, 2]),
    ]

    mean_12 = torch.tensor(RADAR_MEAN * 4, dtype=torch.float32, device=device).view(1, 12, 1, 1)
    std_12 = torch.tensor(RADAR_STD * 4, dtype=torch.float32, device=device).view(1, 12, 1, 1)

    model_specs = [
        ("NEXRAD", PROJECT_ROOT / "outputs" / "checkpoints_v3_24m"),
        ("ImageNet-22k", PROJECT_ROOT / "outputs" / "checkpoints_v3_in22k_24m"),
    ]

    rng = np.random.default_rng(seed)
    all_results = {mname: {sc[0]: {"d_acc": [], "d_wf1": [], "d_mf1_4": [], "d_csi_heavy": []} for sc in scenarios} for mname, _ in model_specs}
    baselines_log = {mname: [] for mname, _ in model_specs}

    def eval_uint8_tensor(model, x_u8: np.ndarray, perm_map: Dict[int, np.ndarray] = None) -> np.ndarray:
        """
        x_u8: (N, 4, 3, 224, 224) uint8 trong RAM.
        perm_map: {frame_idx: permutation_array} — hoán vị ngay khi cắt batch, KHÔNG copy 3GB RAM!
        """
        N_val = x_u8.shape[0]
        preds_out = np.empty(N_val, dtype=np.int64)
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            for start in range(0, N_val, batch_size):
                end = min(start + batch_size, N_val)
                if perm_map is None:
                    bx = x_u8[start:end].reshape(end - start, 12, 224, 224)
                else:
                    frames = []
                    for j in range(4):
                        if j in perm_map:
                            frames.append(x_u8[perm_map[j][start:end], j])
                        else:
                            frames.append(x_u8[start:end, j])
                    bx = np.concatenate(frames, axis=1)  # (B, 12, 224, 224)
                tx = torch.from_numpy(bx).to(device=device, dtype=torch.float32, non_blocking=True)
                tx.div_(255.0).sub_(mean_12).div_(std_12)
                logits = model(tx)
                preds_out[start:end] = logits.argmax(dim=1).cpu().numpy()
        return preds_out

    def calc_core(y_t, y_p):
        acc = accuracy_score(y_t, y_p) * 100.0
        wf1 = f1_score(y_t, y_p, average="weighted", zero_division=0) * 100.0
        f1s = f1_score(y_t, y_p, labels=[0, 1, 2, 3, 4], average=None, zero_division=0)
        mf1_4 = float(np.mean(f1s[:4]) * 100.0)
        bt = (y_t >= 3).astype(int)
        bp = (y_p >= 3).astype(int)
        h = np.sum((bt == 1) & (bp == 1))
        m = np.sum((bt == 1) & (bp == 0))
        fa = np.sum((bt == 0) & (bp == 1))
        csi = float(h / max(h + m + fa, 1) * 100.0)
        return acc, wf1, mf1_4, csi

    for fold in folds:
        t_fold = time.time()
        print(f"\n[INFO] Loading validation fold {fold} into RAM")
        _, val_loader, _, _ = get_v3_kfold_loaders(fold_idx=fold, k=10, horizon="2h", batch_size=batch_size, num_workers=0)
        val_ds = val_loader.dataset
        assert val_ds.use_memmap, "Memmap cache unavailable"
        mmap = np.memmap(val_ds.cache_dat_path, dtype=np.uint8, mode="r", shape=val_ds.cache_shape)
        x_u8 = np.array(mmap[val_ds.cached_indices], copy=True)  # (N_val, 4, 3, 224, 224)
        y_val = val_ds.targets.copy()
        del mmap
        print(f"[INFO] Loaded x_u8 shape={x_u8.shape} ({x_u8.nbytes / 1e9:.2f} GB) in {time.time() - t_fold:.1f}s")

        # Shared permutation indices across both models for paired comparison
        perm_sets = []
        for r in range(n_repeats):
            perm_r = {}
            for sc_name, ch_list in scenarios:
                perm_idx = rng.permutation(len(y_val))
                perm_r[sc_name] = {j: perm_idx for j in ch_list}
            perm_sets.append(perm_r)

        for mname, ckpt_dir in model_specs:
            t_m = time.time()
            model = build_convnext_v3(num_classes=5, in_channels=12, pretrained_mode="scratch").to(device)
            ckpt = torch.load(ckpt_dir / f"best_model_v3_fold_{fold}.pth", map_location=device, weights_only=True)
            model.load_state_dict(ckpt)
            model.eval()

            base_preds = eval_uint8_tensor(model, x_u8, perm_map=None)
            b_acc, b_wf1, b_mf1_4, b_csi = calc_core(y_val, base_preds)
            baselines_log[mname].append({"fold": fold, "acc": b_acc, "wf1": b_wf1, "mf1_4": b_mf1_4, "csi_heavy": b_csi})
            print(f"  [{mname} F{fold}] baseline: acc={b_acc:.2f}%, wf1={b_wf1:.2f}%, mf1_4={b_mf1_4:.2f}%, heavy_csi={b_csi:.2f}%")

            for r in range(n_repeats):
                for sc_name, _ in scenarios:
                    p_preds = eval_uint8_tensor(model, x_u8, perm_map=perm_sets[r][sc_name])
                    p_acc, p_wf1, p_mf1_4, p_csi = calc_core(y_val, p_preds)
                    all_results[mname][sc_name]["d_acc"].append(b_acc - p_acc)
                    all_results[mname][sc_name]["d_wf1"].append(b_wf1 - p_wf1)
                    all_results[mname][sc_name]["d_mf1_4"].append(b_mf1_4 - p_mf1_4)
                    all_results[mname][sc_name]["d_csi_heavy"].append(b_csi - p_csi)

            print(f"  [{mname} F{fold}] done {1 + n_repeats * len(scenarios)} passes in {time.time() - t_m:.1f}s")
            del model, ckpt
            torch.cuda.empty_cache()

        del x_u8

    summary = {"folds": folds, "n_repeats": n_repeats, "baselines": baselines_log, "importance": {}}
    print("\n[INFO] Permutation feature importance summary (performance drop):")
    for mname, _ in model_specs:
        summary["importance"][mname] = {}
        print(f"\n[{mname}]")
        print(f"{'Scenario':<42} | {'dAcc (%)':>14} | {'dWF1 (%)':>14} | {'dMF1_4 (%)':>14} | {'dCSI_H+ (%)':>14}")
        print("-" * 108)
        for sc_name, _ in scenarios:
            d = all_results[mname][sc_name]
            rec = {}
            for k in ("d_acc", "d_wf1", "d_mf1_4", "d_csi_heavy"):
                arr = np.array(d[k], dtype=np.float64)
                rec[k + "_mean"] = float(np.mean(arr))
                rec[k + "_std"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            summary["importance"][mname][sc_name] = rec
            label_clean = sc_name.replace("\n", " ")
            print(
                f"{label_clean:<42} | "
                f"{rec['d_acc_mean']:>+6.2f}±{rec['d_acc_std']:<5.2f} | "
                f"{rec['d_wf1_mean']:>+6.2f}±{rec['d_wf1_std']:<5.2f} | "
                f"{rec['d_mf1_4_mean']:>+6.2f}±{rec['d_mf1_4_std']:<5.2f} | "
                f"{rec['d_csi_heavy_mean']:>+6.2f}±{rec['d_csi_heavy_std']:<5.2f}"
            )
    return summary


# Generate 300 DPI diagnostic figures
def plot_all_figures(
    nex: Dict,
    in22k: Dict,
    boot_res: Dict,
    boot_diffs: Dict[str, np.ndarray],
    cal_payload: Dict,
    pfi_res: Dict | None,
):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    img_dir = PROJECT_ROOT / "2. Image"
    img_dir.mkdir(parents=True, exist_ok=True)

    n_total = len(nex["targets"])
    n_folds = len(nex["fold_metrics"])

    # Figure A: ablation_nexrad_speedup.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))
    metrics_lbl = ["Accuracy", "Weighted F1", "Macro F1\n(4 lớp)", "F1 Mưa to", "CSI Dông", "ETS Dông"]
    bs = boot_res["bootstrap"]
    keys_plot = ["Accuracy", "Weighted_F1", "Macro_F1_4cls", "F1_Heavy", "Heavy+_CSI", "Heavy+_ETS"]
    in_vals = [bs[k]["in22k"] for k in keys_plot]
    nx_vals = [bs[k]["nexrad"] for k in keys_plot]
    diffs_v = [bs[k]["diff"] for k in keys_plot]

    xm = np.arange(len(metrics_lbl))
    w = 0.36
    b_in = ax1.bar(xm - w / 2, in_vals, w, label=f"ImageNet-22k (N={n_total:,})", color="#3b82f6", alpha=0.9)
    b_nx = ax1.bar(xm + w / 2, nx_vals, w, label=f"NEXRAD Transfer (N={n_total:,})", color="#f97316", alpha=0.92)
    for bar in b_in:
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1d4ed8")
    for bar, dv in zip(b_nx, diffs_v):
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.2f}%\n({dv:+.2f})", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#c2410c")

    ax1.set_xticks(xm)
    ax1.set_xticklabels(metrics_lbl, fontsize=9.2, fontweight="bold")
    ax1.set_ylim(50, 86.5)
    ax1.set_ylabel("Hiệu năng Out-of-Fold mốc +2h (%)", fontsize=10, fontweight="bold")
    ax1.set_title(f"(a) Đối chứng 1-1 ImageNet-22k vs NEXRAD ({n_folds} Folds)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.6, frameon=True)

    # Panel (b): Fold-by-fold accuracy comparison
    folds_x = np.arange(n_folds)
    in_f_acc = [r["acc"] for r in in22k["fold_metrics"]]
    nx_f_acc = [r["acc"] for r in nex["fold_metrics"]]
    nx_arr = np.array(nx_f_acc, dtype=np.float64)
    in_arr = np.array(in_f_acc, dtype=np.float64)
    wins = int(np.sum(nx_arr > in_arr))
    losses = int(np.sum(nx_arr < in_arr))

    ax2.plot(folds_x, in_f_acc, marker="o", linewidth=2.2, markersize=6.5, color="#3b82f6", label=f"ImageNet-22k (Mean: {np.mean(in_f_acc):.2f}% ± {np.std(in_f_acc, ddof=1):.2f}%)")
    ax2.plot(folds_x, nx_f_acc, marker="s", linewidth=2.2, markersize=6.5, color="#f97316", label=f"NEXRAD Transfer (Mean: {np.mean(nx_f_acc):.2f}% ± {np.std(nx_f_acc, ddof=1):.2f}%)")
    if wins > 0:
        ax2.fill_between(
            folds_x, in_arr, nx_arr,
            where=(nx_arr >= in_arr), interpolate=True,
            color="#fed7aa", alpha=0.45,
            label=f"NEXRAD > IN22k ({wins}/{n_folds} folds)",
        )
    if losses > 0:
        ax2.fill_between(
            folds_x, in_arr, nx_arr,
            where=(nx_arr < in_arr), interpolate=True,
            color="#bfdbfe", alpha=0.45,
            label=f"IN22k > NEXRAD ({losses}/{n_folds} folds)",
        )
    for i in range(n_folds):
        diff = nx_f_acc[i] - in_f_acc[i]
        y_off = 0.22 if i != 1 else 0.28
        y_anchor = max(nx_f_acc[i], in_f_acc[i]) + y_off
        txt_col = "#c2410c" if diff >= 0 else "#1d4ed8"
        ax2.text(i, y_anchor, f"{diff:+.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=txt_col)
    ax2.set_xticks(folds_x)
    ax2.set_xticklabels([f"F{i}" for i in range(n_folds)], fontsize=9.5, fontweight="bold")
    ax2.set_ylim(73.5, 79.4)
    ax2.set_ylabel("Validation Accuracy từng Fold (%)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Chỉ số Fold kiểm định chéo phân tầng", fontsize=10, fontweight="bold")
    ft = boot_res["fold_tests"]
    pt_str = f"p={ft['acc_p_t']:.1e}" if ft["acc_p_t"] < 1e-3 else f"p={ft['acc_p_t']:.4f}"
    pw_val = ft["acc_p_wilcoxon_1sided"]
    pw_str = "p<0.001" if pw_val < 1e-3 else f"p={pw_val:.4f}"
    ax2.set_title(f"(b) So sánh từng Fold ({wins}/{n_folds} folds; Paired t: {pt_str}, Wilcoxon: {pw_str})", fontsize=10.3, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    p_ab = img_dir / "ablation_nexrad_speedup.png"
    plt.savefig(p_ab, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved figure: {p_ab}")

    # Figure B: paired_bootstrap_24m.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))

    dist_specs = [
        ("Accuracy", "Δ Accuracy (%)", "#2563eb"),
        ("Weighted_F1", "Δ Weighted F1 (%)", "#059669"),
        ("F1_Heavy", "Δ F1 Heavy rain (%)", "#d97706"),
        ("Heavy+_CSI", "Δ CSI Dông nguy hiểm (%)", "#dc2626"),
    ]
    for key, lbl, col in dist_specs:
        d = boot_diffs[key]
        v = bs[key]
        ax1.hist(d, bins=45, density=True, alpha=0.38, color=col, edgecolor=col, linewidth=0.5,
                 label=f"{lbl}: {v['diff']:+.2f}% [95% CI: {v['ci95_low']:+.2f}%, {v['ci95_high']:+.2f}%]")
        ax1.axvline(v["diff"], color=col, linestyle="-", linewidth=1.8)
    ax1.axvline(0.0, color="#111827", linestyle="--", linewidth=1.6, label="Giả thuyết không H0: Δ = 0")
    ax1.set_ylim(0, 2.95)
    ax1.set_xlabel("Độ chênh lệch hiệu năng Δ = NEXRAD − ImageNet-22k (%)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Mật độ phân phối Bootstrap", fontsize=10, fontweight="bold")
    ax1.set_title(f"(a) Phân phối Paired Bootstrap (B = {boot_res['B']:,}, N = {n_total:,})", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    forest_items = [
        ("Accuracy", "OOF Accuracy"),
        ("Weighted_F1", "OOF Weighted F1"),
        ("Macro_F1_4cls", "Macro F1 (4 lớp chính)"),
        ("F1_Light", "F1 Mưa nhẹ"),
        ("F1_Moderate", "F1 Mưa vừa"),
        ("F1_Heavy", "F1 Mưa to (Heavy)"),
        ("Heavy+_POD", "Heavy+ POD"),
        ("Heavy+_CSI", "Heavy+ CSI"),
        ("Heavy+_ETS", "Heavy+ ETS"),
        ("Heavy+_FAR", "Heavy+ FAR (âm = tốt hơn)"),
    ]
    y_pos = np.arange(len(forest_items))[::-1]
    for yi, (key, lbl) in zip(y_pos, forest_items):
        v = bs[key]
        col = "#059669" if (key != "Heavy+_FAR" and v["ci95_low"] > 0) or (key == "Heavy+_FAR" and v["ci95_high"] < 0) else "#64748b"
        ax2.errorbar(
            v["diff"], yi,
            xerr=[[v["diff"] - v["ci95_low"]], [v["ci95_high"] - v["diff"]]],
            fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4, markersize=6
        )
        offset_x = v["ci95_high"] + 0.15 if v["diff"] >= 0 else v["ci95_low"] - 0.15
        ha_align = "left" if v["diff"] >= 0 else "right"
        ax2.text(offset_x, yi, f"{v['diff']:+.2f}%", va="center", ha=ha_align, fontsize=8.3, fontweight="bold", color=col)

    p_vals = [bs[k]["p_two_sided"] for k, _ in forest_items]
    max_p = max(p_vals)
    n_sig = sum(p < 0.05 for p in p_vals)
    if max_p < 1e-3:
        p_note = f"all p <= {max_p:.1e}"
    elif n_sig == len(forest_items):
        p_note = f"all p <= {max_p:.4f}"
    else:
        p_note = f"{n_sig}/{len(forest_items)} metrics p < 0.05"

    ax2.axvline(0.0, color="#111827", linestyle="--", linewidth=1.4)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([x[1] for x in forest_items], fontsize=9.2, fontweight="bold")
    ax2.set_xlim(-4.2, 5.2)
    ax2.set_xlabel("Chênh lệch Δ = NEXRAD − ImageNet-22k (%) kèm 95% Bootstrap CI", fontsize=10, fontweight="bold")
    ax2.set_title(f"(b) Khoảng tin cậy 95% Bootstrap ({p_note})", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.45)

    plt.tight_layout()
    p_boot = img_dir / "paired_bootstrap_24m.png"
    plt.savefig(p_boot, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved figure: {p_boot}")

    # ------------------------------------------------------------------
    # HÌNH C: calibration_reliability_24m.png — Hiệu chuẩn Temperature Scaling
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5))

    # Panel (a): Top-label Reliability Diagram
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.4, label="Hiệu chuẩn lý tưởng (y = x)")
    styles = [
        ("ImageNet-22k", "before", "#93c5fd", "--", "o", "ImageNet-22k gốc"),
        ("ImageNet-22k", "after", "#1d4ed8", "-", "o", "ImageNet-22k + TempScale"),
        ("NEXRAD", "before", "#fdba74", "--", "s", "NEXRAD gốc"),
        ("NEXRAD", "after", "#c2410c", "-", "s", "NEXRAD + TempScale"),
    ]
    for mname, stage, col, ls, mk, lbl_base in styles:
        info = cal_payload[mname][stage]
        bins = [b for b in info["bins_top"] if b["count"] >= 30]
        xs = [b["avg_conf"] for b in bins]
        ys = [b["avg_acc"] for b in bins]
        t_str = f", T={cal_payload[mname]['T_mean']:.2f}" if stage == "after" else ""
        lbl = f"{lbl_base} (ECE={info['ece_top']:.2f}%, Brier={info['brier_multi']:.3f}{t_str})"
        ax1.plot(xs, ys, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5, color=col, label=lbl)

    ax1.set_xlim(0.25, 1.0)
    ax1.set_ylim(0.25, 1.0)
    ax1.set_xlabel("Xác suất tự tin dự đoán trung bình (Confidence)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Độ chính xác thực nghiệm (Empirical Accuracy)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Biểu đồ độ tin cậy tổng thể (Top-label Reliability Diagram)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel (b): Binary Heavy+ (>= 47.5 dBZ) Calibration Curve
    ax2.plot([0, 1], [0, 1], "k--", linewidth=1.4, label="Hiệu chuẩn lý tưởng (y = x)")
    for mname, stage, col, ls, mk, lbl_base in styles:
        info = cal_payload[mname][stage]
        bins = [b for b in info["bins_heavy"] if b["count"] >= 30]
        xs = [b["avg_prob"] for b in bins]
        ys = [b["emp_freq"] for b in bins]
        lbl = f"{lbl_base} (ECE={info['ece_heavy']:.2f}%, Brier={info['brier_heavy']:.4f})"
        ax2.plot(xs, ys, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5, color=col, label=lbl)

    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel("Xác suất cảnh báo mưa to/dông dự báo P(Z ≥ 47.5 dBZ)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Tần suất xảy ra mưa to/dông thực tế", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Hiệu chuẩn xác suất cảnh báo Dông nguy hiểm (Heavy+)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    plt.tight_layout()
    p_cal = img_dir / "calibration_reliability_24m.png"
    plt.savefig(p_cal, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved figure: {p_cal}")

    # Figure D: permutation_importance_24m.png
    if pfi_res is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))

        single_keys = ["t0 (0', LR)", "t3 (+3', SR)", "t10 (+10', LR)", "t13 (+13', SR)"]
        x1 = np.arange(len(single_keys))
        w1 = 0.35

        nx_imp = pfi_res["importance"]["NEXRAD"]
        in_imp = pfi_res["importance"]["ImageNet-22k"]

        # Panel (a): Single-frame permutation accuracy drop
        nx_da = [nx_imp[k]["d_acc_mean"] for k in single_keys]
        nx_da_s = [nx_imp[k]["d_acc_std"] for k in single_keys]
        in_da = [in_imp[k]["d_acc_mean"] for k in single_keys]
        in_da_s = [in_imp[k]["d_acc_std"] for k in single_keys]

        b1 = ax1.bar(x1 - w1 / 2, in_da, w1, yerr=in_da_s, capsize=4, label="ImageNet-22k (ΔAccuracy)", color="#3b82f6", alpha=0.88)
        b2 = ax1.bar(x1 + w1 / 2, nx_da, w1, yerr=nx_da_s, capsize=4, label="NEXRAD Transfer (ΔAccuracy)", color="#f97316", alpha=0.90)
        for bars, errs, col in [(b1, in_da_s, "#1d4ed8"), (b2, nx_da_s, "#c2410c")]:
            for bar, er in zip(bars, errs):
                v = bar.get_height()
                lbl_val = f"-{v:.2f}%" if v >= 0 else f"+{-v:.2f}%"
                ax1.text(bar.get_x() + bar.get_width() / 2, max(v, 0) + er + 0.35, lbl_val, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=col)

        ax1.set_xticks(x1)
        ax1.set_xticklabels(single_keys, fontsize=9.8, fontweight="bold")
        ax1.set_ylabel("Mức sụt giảm Accuracy khi hoán vị (%)", fontsize=10, fontweight="bold")
        ax1.set_title("(a) Độ quan trọng của từng khung hình đơn lẻ [t0, t3, t10, t13]", fontsize=10.8, fontweight="bold", pad=10)
        ax1.set_ylim(0, max(max(a + s for a, s in zip(nx_da, nx_da_s)), max(a + s for a, s in zip(in_da, in_da_s))) * 1.25 + 1.0)
        ax1.grid(axis="y", linestyle="--", alpha=0.45)
        ax1.legend(loc="upper left", fontsize=8.8, frameon=True)

        # Panel (b): Multi-frame group permutation drops
        group_keys = [
            "Quá khứ sớm {t0, t3}",
            "Cận hiện tại {t10, t13}",
            "Xáo trộn 3 khung quá khứ {t0,t3,t10}\n(Chỉ giữ t13)",
        ]
        group_lbls = ["Xáo trộn nửa đầu\n{t0, t3}", "Xáo trộn nửa sau\n{t10, t13}", "Xáo trộn 3 khung cũ\n(Chỉ giữ t13)"]
        x2 = np.arange(len(group_keys))
        nx_g_acc = [nx_imp[k]["d_acc_mean"] for k in group_keys]
        nx_g_csi = [nx_imp[k]["d_csi_heavy_mean"] for k in group_keys]
        nx_g_acc_s = [nx_imp[k]["d_acc_std"] for k in group_keys]
        nx_g_csi_s = [nx_imp[k]["d_csi_heavy_std"] for k in group_keys]

        bg1 = ax2.bar(x2 - w1 / 2, nx_g_acc, w1, yerr=nx_g_acc_s, capsize=4, label="NEXRAD: ΔAccuracy (%)", color="#059669", alpha=0.90)
        bg2 = ax2.bar(x2 + w1 / 2, nx_g_csi, w1, yerr=nx_g_csi_s, capsize=4, label="NEXRAD: ΔCSI Dông Heavy+ (%)", color="#dc2626", alpha=0.88)
        for bars, errs, col in [(bg1, nx_g_acc_s, "#047857"), (bg2, nx_g_csi_s, "#b91c1c")]:
            for bar, er in zip(bars, errs):
                v = bar.get_height()
                lbl_val = f"-{v:.2f}%" if v >= 0 else f"+{-v:.2f}%"
                ax2.text(bar.get_x() + bar.get_width() / 2, max(v, 0) + er + 0.85, lbl_val, ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=col)

        ax2.set_xticks(x2)
        ax2.set_xticklabels(group_lbls, fontsize=9.5, fontweight="bold")
        ax2.set_ylabel("Mức sụt giảm hiệu năng (%)", fontsize=10, fontweight="bold")
        ax2.set_title("(b) Mức sụt giảm hiệu năng khi hoán vị nhóm khung hình (NEXRAD)", fontsize=10.8, fontweight="bold", pad=10)
        ax2.set_ylim(0, max(max(a + s for a, s in zip(nx_g_acc, nx_g_acc_s)), max(a + s for a, s in zip(nx_g_csi, nx_g_csi_s))) * 1.24 + 2.0)
        ax2.grid(axis="y", linestyle="--", alpha=0.45)
        ax2.legend(loc="upper left", fontsize=8.8, frameon=True)

        plt.tight_layout()
        p_pfi = img_dir / "permutation_importance_24m.png"
        plt.savefig(p_pfi, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] Saved figure: {p_pfi}")


def main():
    parser = argparse.ArgumentParser(description="Statistical analysis, probability calibration, and temporal PFI")
    parser.add_argument("--B", type=int, default=10000, help="Bootstrap iterations (default: 10000)")
    parser.add_argument("--B_auc", type=int, default=5000, help="Bootstrap iterations for Very heavy ROC-AUC")
    parser.add_argument("--skip_pfi", action="store_true", help="Skip Module 3 (GPU PFI)")
    parser.add_argument("--load_pfi_json", action="store_true", help="Reuse saved PFI metrics from JSON")
    parser.add_argument("--pfi_folds", type=str, default="0,4,8", help="Comma-separated fold indices for PFI")
    parser.add_argument("--pfi_repeats", type=int, default=3, help="Permutation repeats per fold")
    parser.add_argument("--batch_size", type=int, default=64, help="GPU inference batch size for PFI")
    args = parser.parse_args()

    nex_dir = PROJECT_ROOT / "outputs" / "checkpoints_v3_24m"
    in_dir = PROJECT_ROOT / "outputs" / "checkpoints_v3_in22k_24m"

    print("[INFO] Loading 10-fold OOF predictions (NEXRAD and ImageNet-22k)")
    nex = load_oof_aligned(nex_dir)
    in22k = load_oof_aligned(in_dir)

    assert np.array_equal(nex["indices"], in22k["indices"]), "OOF index mismatch between models"
    assert np.array_equal(nex["targets"], in22k["targets"]), "OOF target mismatch between models"
    print(f"[INFO] Aligned OOF samples: N={len(nex['targets']):,}")

    # Module 1: Paired Bootstrap
    boot_res, boot_diffs = run_paired_bootstrap(
        y_true=nex["targets"],
        preds_nex=nex["preds"],
        preds_in=in22k["preds"],
        probs_nex=nex["probs"],
        probs_in=in22k["probs"],
        fold_df_nex=pd.DataFrame(nex["fold_metrics"]),
        fold_df_in=pd.DataFrame(in22k["fold_metrics"]),
        B=args.B,
        B_auc=args.B_auc,
    )

    # Module 2: Calibration & Temperature Scaling
    cal_res, cal_payload = run_calibration_analysis(nex, in22k)

    # Module 3: Permutation Feature Importance
    out_json = PROJECT_ROOT / "outputs" / "metadata" / "statistical_analysis_24m.json"
    pfi_res = None
    if args.load_pfi_json and out_json.exists():
        with open(out_json, "r", encoding="utf-8") as f:
            pfi_res = json.load(f).get("module3_pfi")
        print(f"[INFO] Loaded cached PFI results from: {out_json}")
    elif not args.skip_pfi:
        folds = [int(x.strip()) for x in args.pfi_folds.split(",") if x.strip() != ""]
        pfi_res = run_temporal_pfi(folds=folds, n_repeats=args.pfi_repeats, batch_size=args.batch_size)

    plot_all_figures(nex, in22k, boot_res, boot_diffs, cal_payload, pfi_res)

    full_report = {
        "n_samples": int(len(nex["targets"])),
        "nexrad_summary": {
            "total_hours": nex["total_hours"],
            "total_epochs": nex["total_epochs"],
            "fold_metrics": nex["fold_metrics"],
            "confusion_matrix": confusion_matrix(nex["targets"], nex["preds"]).tolist(),
        },
        "in22k_summary": {
            "total_hours": in22k["total_hours"],
            "total_epochs": in22k["total_epochs"],
            "fold_metrics": in22k["fold_metrics"],
            "confusion_matrix": confusion_matrix(in22k["targets"], in22k["preds"]).tolist(),
        },
        "module1_paired_bootstrap": boot_res,
        "module2_calibration": cal_res,
        "module3_pfi": pfi_res,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    print(f"[INFO] Saved statistical summary: {out_json}")


if __name__ == "__main__":
    main()
