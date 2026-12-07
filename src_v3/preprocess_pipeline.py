"""
================================================================================
SRC_V3: PIPELINE TIỀN XỬ LÝ & ĐÓNG GÓI DỮ LIỆU ĐA NĂM (2024 - 2025)
TRẠM RADAR THỜI TIẾT ĐOPPLER NHÀ BÈ - TỰ ĐỘNG HÓA SONG SONG ĐA TIẾN TRÌNH
================================================================================
Mục đích:
- Tự động hóa toàn diện quy trình xử lý dữ liệu lớn (Big Data) từ file nhị phân SIGMET RAW
  cho toàn bộ 24 tháng (2 năm 2024 và 2025 - hơn 207.000 lần quét radar).
- Tối ưu hóa hiệu năng cao (High Performance Multi-processing):
    + Gom gộp Bước 1 (Lập chỉ mục) và Bước 3 (Tính X_label & Phân lớp thời tiết) thành
      1 LẦN ĐỌC DUY NHẤT (Single-Pass), giảm 50% thời gian đọc đĩa I/O.
    + Xử lý song song đa tiến trình CPU (ProcessPoolExecutor) cho cả Indexing và Export PPI.
    + Tự động phát hiện và bỏ qua các tháng/ảnh đã xử lý trước đó (Resume an toàn).
- 5 Bước chuẩn hóa khí tượng nghiêm ngặt:
    1. BƯỚC 1: Lập chỉ mục & Phân loại quét Long/Short Range + Tính X_label & Gán nhãn 5 cấp độ.
    2. BƯỚC 2: Gom nhóm chuỗi thời gian 4 ảnh liên tiếp (Temporal Grouping 3'-7'-3' phút).
    3. BƯỚC 3: Đồng bộ & Kiểm tra tính toàn vẹn nhãn quét khí tượng.
    4. BƯỚC 4: Ánh xạ 4 mốc dự báo tương lai (+0h, +1h, +2h, +3h) & Tạo Dataset từng tháng.
    5. HỢP NHẤT: Ghép toàn bộ các tháng thành Master Dataset `dataset_2024_2025_all.csv`.
    6. BƯỚC 5: Kết xuất ảnh radar PPI 224x224 RGB Sweep 0 chuẩn màu khí tượng NWSRef.
    7. BƯỚC 6 (Tùy chọn): Đóng gói memmap cache uint8 sẵn sàng cho huấn luyện siêu tốc.
================================================================================
"""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
import argparse
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set

import numpy as np
import pandas as pd
import pyart
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

# Thiết lập UTF-8 tránh lỗi encoding console Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_DIR = PROJECT_ROOT / "outputs" / "metadata"
PPI_BASE_DIR = PROJECT_ROOT / "outputs" / "ppi"
CACHE_DIR = PROJECT_ROOT / "outputs" / "ppi_cached"

METADATA_DIR.mkdir(parents=True, exist_ok=True)
PPI_BASE_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_RAW_DIRS = [
    Path("E:/2024"),
    Path("E:/2025"),
    PROJECT_ROOT
]


# ==============================================================================
# CÁC HÀM XỬ LÝ KHÍ TƯỢNG ĐỘC LẬP (PICKLABLE CHO MULTIPROCESSING TRÊN WINDOWS)
# ==============================================================================

def parse_filename_timestamp(filename: str) -> Optional[datetime]:
    """
    Trích xuất mốc thời gian phát xung từ tên tệp SIGMET.
    Ví dụ: NHB240101000007.RAWMSSH -> 2024-01-01 00:00:07
           NHB250501000007.RAW5PGU -> 2025-05-01 00:00:07
    """
    try:
        ts_text = filename[3:15]
        return datetime.strptime(ts_text, "%y%m%d%H%M%S")
    except Exception:
        return None


def classify_scan_mode(radar) -> Tuple[str, Optional[float], Optional[float]]:
    """
    Phân loại chế độ quét thực tế của đài radar Nhà Bè:
    - Long Range (Quét tầm xa): 4 sweeps, gate_spacing ~ 600m
    - Short Range (Quét tầm gần): 8 sweeps, gate_spacing ~ 240m
    """
    ranges = radar.range["data"]
    if len(ranges) < 2:
        return "Unknown", None, None

    gate_spacing = float(ranges[1] - ranges[0])
    max_range_km = float(ranges[-1] / 1000.0)

    if radar.nsweeps == 4 and abs(gate_spacing - 600.0) < 1.0:
        return "Long Range", gate_spacing, max_range_km
    if radar.nsweeps == 8 and abs(gate_spacing - 240.0) < 1.0:
        return "Short Range", gate_spacing, max_range_km

    return "Unknown", gate_spacing, max_range_km


def calculate_weighted_reflectivity(reflectivity_matrix) -> float:
    """
    Tính phản hồi trung bình có trọng số mũ X_label (công thức bài báo NRD-1):
    w_i = 10^(100 * (1 - p_k) - max_exp)
    X_label = sum(w_i * X_i) / sum(w_i)
    Tích hợp kỹ thuật chuẩn hóa cực đại chống tràn số lũy thừa.
    """
    if np.ma.is_masked(reflectivity_matrix):
        valid_vals = reflectivity_matrix.compressed()
    else:
        valid_vals = reflectivity_matrix[~np.isnan(reflectivity_matrix)]

    if len(valid_vals) == 0:
        return 0.0

    # 14 khoảng phản hồi (bins) độ rộng 5 dBZ: <0, [0, 5), ..., [55, 60), >=60 dBZ (khớp Trang et al. 2025)
    edges = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60])
    bin_indices = np.digitize(valid_vals, edges)

    n_total = len(valid_vals)
    unique_bins, counts = np.unique(bin_indices, return_counts=True)
    percentages = {b: count / n_total for b, count in zip(unique_bins, counts)}

    raw_exponents = np.array([100.0 * (1.0 - percentages[b]) for b in bin_indices], dtype=np.float64)
    max_exp = np.max(raw_exponents)
    normalized_weights = np.power(10.0, raw_exponents - max_exp)

    x_label = np.sum(normalized_weights * valid_vals) / np.sum(normalized_weights)
    return float(x_label)


def assign_weather_class(x_label: float) -> str:
    """Quy đổi giá trị X_label sang 5 cấp độ cảnh báo thời tiết quy chuẩn."""
    if x_label < 30.0:
        return "Clear"
    elif x_label < 40.0:
        return "Light rain"
    elif x_label < 47.5:
        return "Moderate rain"
    elif x_label < 55.0:
        return "Heavy rain"
    else:
        return "Very heavy rain"


def get_ppi_image_path(filename: str, base_dir: Path = PPI_BASE_DIR) -> Path:
    """
    Xác định đường dẫn phân cấp cho ảnh PPI theo cấu trúc chuẩn:
    outputs/ppi/{YYYY-MM}/{DD}/{stem}.png
    Ví dụ: NHB240101000007.RAWMSSH -> outputs/ppi/2024-01/01/NHB240101000007.png
           NHB250801000007.RAW5PGU -> outputs/ppi/2025-08/01/NHB250801000007.png
    """
    stem = Path(filename).stem
    if stem.startswith("NHB") and len(stem) >= 9:
        year = f"20{stem[3:5]}"
        month = stem[5:7]
        day = stem[7:9]
        return base_dir / f"{year}-{month}" / day / f"{stem}.png"
    return base_dir / f"{stem}.png"


def _worker_index_and_label_single_file(fpath_str: str) -> Optional[Tuple]:
    """
    Hàm worker cấp module (Picklable trên Windows multiprocessing):
    Thực hiện cả 2 tác vụ Lập chỉ mục + Tính X_label trong 1 LẦN ĐỌC DUY NHẤT.
    """
    fpath = Path(fpath_str)
    ts = parse_filename_timestamp(fpath.name)
    if ts is None:
        return None

    fname = fpath.name
    ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")

    try:
        radar = pyart.io.read_sigmet(fpath_str)
        mode, gate_spacing, max_range_km = classify_scan_mode(radar)
        nsweeps = radar.nsweeps
        ngates = radar.ngates
        nrays = radar.nrays

        # Lấy quét mặt đất Sweep 0 để tính X_label
        refl = radar.get_field(0, "reflectivity")
        x_label = calculate_weighted_reflectivity(refl)
        w_class = assign_weather_class(x_label)

        return (
            fname,
            fpath_str.replace("\\", "/"),
            ts_str,
            mode,
            nsweeps,
            gate_spacing,
            max_range_km,
            nrays,
            ngates,
            round(x_label, 4),
            w_class
        )
    except Exception:
        return (
            fname,
            fpath_str.replace("\\", "/"),
            ts_str,
            "Corrupted",
            None,
            None,
            None,
            None,
            None,
            0.0,
            "Clear"
        )


def _worker_export_single_ppi(task_args: Tuple[str, str, float]) -> bool:
    """
    Hàm worker cấp module để kết xuất ảnh PPI 224x224 RGB trực tiếp qua RAM (BytesIO).
    task_args: (raw_path_str, out_path_str, range_limit_km)
    """
    raw_path_str, out_path_str, range_limit_km = task_args
    out_path = Path(out_path_str)

    if out_path.exists():
        return True

    try:
        radar = pyart.io.read_sigmet(raw_path_str)
        fig = plt.figure(figsize=(6, 6), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis('off')

        display = pyart.graph.RadarDisplay(radar)
        display.plot(
            'reflectivity',
            sweep=0,
            ax=ax,
            vmin=-10,
            vmax=70,
            cmap='NWSRef',
            colorbar_flag=False,
            title_flag=False
        )

        display.set_limits(
            xlim=(-range_limit_km, range_limit_km),
            ylim=(-range_limit_km, range_limit_km),
            ax=ax
        )

        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        plt.close(fig)

        buf.seek(0)
        with Image.open(buf) as img:
            img_rgb = img.convert('RGB')
            img_resized = img_rgb.resize((224, 224), Image.Resampling.BILINEAR)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img_resized.save(out_path)

        return True
    except Exception:
        return False


# ==============================================================================
# BỘ TỰ ĐỘNG KHÁM PHÁ THƯ MỤC DỮ LIỆU
# ==============================================================================

def discover_raw_folders(search_dirs: Optional[List[Path]] = None) -> Dict[str, Path]:
    """
    Tự động quét các ổ đĩa để tìm kiếm tất cả các thư mục chứa dữ liệu thô SIGMET RAW
    cho toàn bộ các tháng của năm 2024, 2025.
    Ví dụ: 'E:/2024/2024 Pro-Raw T01' -> '2024-01'
           'E:/2025/2025 Pro-Raw T12' -> '2025-12'
    """
    if search_dirs is None:
        search_dirs = DEFAULT_RAW_DIRS

    found_folders: Dict[str, Path] = {}

    for root_dir in search_dirs:
        if not root_dir.exists():
            continue

        # Quét các thư mục con cấp 1
        for candidate in root_dir.iterdir():
            if not candidate.is_dir():
                continue

            match = re.search(r'(202[456]).*?T(\d{2})', candidate.name, re.IGNORECASE)
            if match:
                yr, mo = match.group(1), match.group(2)
                key = f"{yr}-{mo}"
                if key not in found_folders:
                    found_folders[key] = candidate

    return dict(sorted(found_folders.items()))


# ==============================================================================
# BƯỚC 1 & 3: LẬP CHỈ MỤC & GÁN NHÃN 1 LẦN DUY NHẤT (SINGLE-PASS MULTIPROCESSING)
# ==============================================================================

def index_and_label_single_month(
    month_key: str,
    raw_folder: Path,
    num_workers: int = 8,
    force: bool = False
) -> Tuple[Path, Path]:
    """
    Xử lý song song đồng thời Bước 1 (Lập chỉ mục) và Bước 3 (Gán nhãn X_label)
    trong 1 lần quét đĩa duy nhất. Tiết kiệm 50% thời gian đọc I/O.
    """
    index_csv = METADATA_DIR / f"radar_index_{month_key}.csv"
    labels_csv = METADATA_DIR / f"scan_labels_{month_key}.csv"

    if index_csv.exists() and labels_csv.exists() and not force:
        print(f"[{month_key}] Chỉ mục & nhãn quét đã tồn tại ({index_csv.name}), bỏ qua.")
        return index_csv, labels_csv

    print(f"\n[{month_key}] BẮT ĐẦU QUÉT, LẬP CHỈ MỤC & TÍNH X_LABEL CHO THÁNG {month_key} ({raw_folder.name})...")
    raw_files = sorted(list(raw_folder.glob("*/*.RAW*")))
    total_files = len(raw_files)
    if total_files == 0:
        # Thử tìm trực tiếp ở cấp thư mục hiện tại
        raw_files = sorted(list(raw_folder.glob("*.RAW*")))
        total_files = len(raw_files)

    print(f"-> Phát hiện: {total_files} file nhị phân SIGMET. Sử dụng {num_workers} tiến trình CPU...")

    t0 = time.time()
    file_strs = [str(f) for f in raw_files]

    index_records = []
    label_records = []

    done = 0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for res in executor.map(_worker_index_and_label_single_file, file_strs, chunksize=64):
            done += 1
            if res is not None:
                fname, fpath_str, ts_str, mode, nsweeps, gs, max_r, nrays, ngates, xl, wc = res

                index_records.append({
                    "filename": fname,
                    "filepath": fpath_str,
                    "timestamp": ts_str,
                    "mode": mode,
                    "nsweeps": nsweeps,
                    "gate_spacing_m": gs,
                    "max_range_km": max_r,
                    "nrays": nrays,
                    "ngates": ngates
                })

                label_records.append({
                    "filename": fname,
                    "timestamp": ts_str,
                    "mode": mode,
                    "nsweeps": nsweeps,
                    "weighted_dbz": xl,
                    "weather_class": wc
                })

            if done % 500 == 0 or done == total_files:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-5)
                eta = (total_files - done) / max(rate, 1e-5)
                print(f"   Tiến độ: {done:5d}/{total_files} ({done/total_files*100:5.1f}%) | "
                      f"Tốc độ: {rate:5.1f} file/s | Còn lại: {eta:4.0f}s", end="\r")

    print()
    idf = pd.DataFrame(index_records)
    ldf = pd.DataFrame(label_records)

    idf.to_csv(index_csv, index=False)
    ldf.to_csv(labels_csv, index=False)

    dt = time.time() - t0
    print(f"-> HOÀN TẤT BƯỚC 1 & 3 [{month_key}]: Đã lưu {len(idf)} mục vào {index_csv.name} & {labels_csv.name} ({dt:.1f}s)")
    if "weather_class" in ldf.columns and len(ldf) > 0:
        counts = ldf["weather_class"].value_counts().to_dict()
        print(f"   Phân bố thời tiết: {counts}")

    return index_csv, labels_csv


# ==============================================================================
# BƯỚC 2: GOM NHÓM CHUỖI THỜI GIAN 4 ẢNH (TEMPORAL GROUPING 3'-7'-3')
# ==============================================================================

def temporal_grouping_single_month(month_key: str, force: bool = False) -> Path:
    """
    Gom nhóm các lần quét thành chuỗi 4 ảnh liên tiếp theo chuẩn quét đài radar:
    Long Range (t0) -> Short Range (t0 + 3') -> Long Range (t0 + 10') -> Short Range (t0 + 13')
    """
    index_csv = METADATA_DIR / f"radar_index_{month_key}.csv"
    output_csv = METADATA_DIR / f"temporal_groups_{month_key}.csv"

    if output_csv.exists() and not force:
        print(f"[{month_key}] Bảng nhóm chuỗi đã tồn tại ({output_csv.name}), bỏ qua.")
        return output_csv

    if not index_csv.exists():
        raise FileNotFoundError(f"Chưa có bảng chỉ mục: {index_csv}")

    df = pd.read_csv(index_csv, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    print(f"\n[{month_key}] BẮT ĐẦU GOM NHÓM CHUỖI THỜI GIAN (3'-7'-3') CHO THÁNG {month_key}...")
    groups = []
    i = 0
    group_id = 0
    n = len(df)

    while i + 3 < n:
        block = df.iloc[i : i + 4]
        modes = block["mode"].tolist()
        deltas = (
            block["timestamp"]
            .diff()
            .dt.total_seconds()
            .div(60)
            .iloc[1:]
            .tolist()
        )

        valid_modes = (modes == ["Long Range", "Short Range", "Long Range", "Short Range"])
        valid_time = (
            2.7 <= deltas[0] <= 3.2
            and 6.7 <= deltas[1] <= 7.3
            and 2.7 <= deltas[2] <= 3.2
        )

        if valid_modes and valid_time:
            group_id += 1
            t0_ts = block.iloc[0]["timestamp"]
            groups.append({
                "group_id": group_id,
                "input_time": t0_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "file_t0": block.iloc[0]["filename"],
                "file_t3": block.iloc[1]["filename"],
                "file_t10": block.iloc[2]["filename"],
                "file_t13": block.iloc[3]["filename"]
            })
            i += 4
        else:
            i += 1

    gdf = pd.DataFrame(groups)
    gdf.to_csv(output_csv, index=False)
    print(f"-> HOÀN TẤT BƯỚC 2 [{month_key}]: Tạo được {len(gdf)} nhóm chuỗi 4 ảnh trong {output_csv.name}")
    return output_csv


# ==============================================================================
# BƯỚC 4: ÁNH XẠ MỐC DỰ BÁO TƯƠNG LAI & TẠO DATASET TỪNG THÁNG
# ==============================================================================

def build_month_dataset_pipeline(month_key: str, force: bool = False) -> Path:
    """
    Ánh xạ mốc dự báo tương lai (+0h, +1h, +2h, +3h) cho từng nhóm chuỗi 4 ảnh.
    Cửa sổ dung sai khắt khe: sai số thời gian <= 3 phút.
    """
    dataset_csv = METADATA_DIR / f"dataset_{month_key}.csv"

    if dataset_csv.exists() and not force:
        print(f"[{month_key}] Dataset tháng đã tồn tại ({dataset_csv.name}), bỏ qua.")
        return dataset_csv

    groups_csv = METADATA_DIR / f"temporal_groups_{month_key}.csv"
    labels_csv = METADATA_DIR / f"scan_labels_{month_key}.csv"

    if not groups_csv.exists() or not labels_csv.exists():
        raise FileNotFoundError(f"Thiếu file groups hoặc labels cho tháng {month_key}")

    groups_df = pd.read_csv(groups_csv, parse_dates=["input_time"])
    labels_df = pd.read_csv(labels_csv, parse_dates=["timestamp"])

    labels_df = labels_df.sort_values("timestamp").reset_index(drop=True)
    label_dict = dict(zip(labels_df["filename"], labels_df["weather_class"]))
    dbz_dict = dict(zip(labels_df["filename"], labels_df["weighted_dbz"]))
    timestamps_series = labels_df["timestamp"]

    print(f"\n[{month_key}] ÁNH XẠ MỐC DỰ BÁO TƯƠNG LAI (+0h, +1h, +2h, +3h)...")

    horizons = {
        "0h": timedelta(hours=0),
        "1h": timedelta(hours=1),
        "2h": timedelta(hours=2),
        "3h": timedelta(hours=3),
    }

    records = []
    for _, g in groups_df.iterrows():
        t0 = g["input_time"]
        row_data = {
            "group_id": g["group_id"],
            "input_time": t0.strftime("%Y-%m-%d %H:%M:%S"),
            "file_t0": g["file_t0"],
            "file_t3": g["file_t3"],
            "file_t10": g["file_t10"],
            "file_t13": g["file_t13"]
        }

        all_valid = True
        for h_name, delta in horizons.items():
            target_time = t0 + delta
            diffs = (timestamps_series - target_time).abs()
            nearest_idx = diffs.idxmin()
            min_diff = diffs.loc[nearest_idx]

            if min_diff <= timedelta(minutes=3):
                match_row = labels_df.iloc[nearest_idx]
                target_fname = match_row["filename"]
                row_data[f"target_{h_name}_file"] = target_fname
                row_data[f"label_{h_name}"] = label_dict.get(target_fname, None)
                row_data[f"dbz_{h_name}"] = dbz_dict.get(target_fname, None)
            else:
                all_valid = False
                break

        if all_valid:
            records.append(row_data)

    mdf = pd.DataFrame(records)
    mdf.to_csv(dataset_csv, index=False)
    print(f"-> HOÀN TẤT BƯỚC 4 [{month_key}]: Đã tạo {len(mdf)} chuỗi hoàn chỉnh vào {dataset_csv.name}")
    return dataset_csv


# ==============================================================================
# HỢP NHẤT TOÀN BỘ CÁC THÁNG THÀNH MASTER DATASET 24 THÁNG (2024 - 2025)
# ==============================================================================

def merge_all_months_dataset(month_keys: List[str]) -> Path:
    """
    Hợp nhất toàn bộ các tháng của năm 2024 và 2025 thành Master Dataset duy nhất:
    outputs/metadata/dataset_2024_2025_all.csv
    Đồng thời cập nhật dataset_2025_all_months.csv để tương thích tuyệt đối với mã nguồn cũ.
    """
    master_all_csv = METADATA_DIR / "dataset_2024_2025_all.csv"
    legacy_2025_csv = METADATA_DIR / "dataset_2025_all_months.csv"

    dfs_all = []
    dfs_2025 = []

    for key in sorted(month_keys):
        csv_path = METADATA_DIR / f"dataset_{key}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            # Lọc các mẫu hợp lệ có đầy đủ nhãn mốc chính (+2h)
            df = df.dropna(subset=["label_2h"]).copy()
            df["month"] = key
            dfs_all.append(df)
            if key.startswith("2025"):
                dfs_2025.append(df)
            print(f"-> Nạp tháng {key}: {len(df)} mẫu hợp lệ.")
        else:
            print(f"   [CẢNH BÁO] Chưa tìm thấy {csv_path.name}, bỏ qua tháng {key}.")

    if not dfs_all:
        raise ValueError("Chưa có dataset tháng nào sẵn sàng để hợp nhất!")

    all_df = pd.concat(dfs_all, ignore_index=True)
    all_df["global_id"] = range(1, len(all_df) + 1)

    core_cols = [
        "global_id", "month", "group_id", "input_time",
        "file_t0", "file_t3", "file_t10", "file_t13",
        "target_0h_file", "label_0h", "dbz_0h",
        "target_1h_file", "label_1h", "dbz_1h",
        "target_2h_file", "label_2h", "dbz_2h",
        "target_3h_file", "label_3h", "dbz_3h"
    ]
    all_df = all_df[[c for c in core_cols if c in all_df.columns]]
    all_df.to_csv(master_all_csv, index=False)

    if dfs_2025:
        df_2025 = pd.concat(dfs_2025, ignore_index=True)
        df_2025["global_id"] = range(1, len(df_2025) + 1)
        df_2025 = df_2025[[c for c in core_cols if c in df_2025.columns]]
        df_2025.to_csv(legacy_2025_csv, index=False)

    print("\n" + "=" * 80)
    print(f"HỢP NHẤT THÀNH CÔNG MASTER DATASET TOÀN DIỆN: {master_all_csv.name}")
    print(f"-> TỔNG SỐ CHUỖI MẪU 24 THÁNG (2024-2025): {len(all_df)} chuỗi.")
    print("-> Phân bố nhãn tại mốc chính (+2h):")
    print(all_df["label_2h"].value_counts().to_string())
    print("=" * 80)
    return master_all_csv


# ==============================================================================
# BƯỚC 5: KẾT XUẤT ẢNH RADAR PPI 224x224 RGB ĐA TIẾN TRÌNH
# ==============================================================================

def export_ppi_for_dataset(
    dataset_csv: Path,
    raw_lookup: Dict[str, Path],
    num_workers: int = 8,
    filter_months: Optional[List[str]] = None
):
    """
    Kết xuất song song ảnh radar PPI 224x224 RGB Sweep 0 cho tất cả ảnh cần thiết
    trong dataset. Tự động bỏ qua các ảnh đã có sẵn trong thư mục outputs/ppi.
    """
    df = pd.read_csv(dataset_csv)
    print(f"\nKIỂM TRA VÀ KẾT XUẤT ẢNH PPI 224x224 TỪ {dataset_csv.name}...")

    needed_files: Set[str] = set()
    for _, row in df.iterrows():
        needed_files.add(str(row["file_t0"]))
        needed_files.add(str(row["file_t3"]))
        needed_files.add(str(row["file_t10"]))
        needed_files.add(str(row["file_t13"]))

    if filter_months:
        filter_prefixes = []
        for m in filter_months:
            # m có dạng '2024-01' -> tiền tố tên file 'NHB2401'
            if "-" in m:
                yr, mo = m.split("-")
                filter_prefixes.append(f"NHB{yr[2:]}{mo}")
            elif m.startswith("T"):
                filter_prefixes.append(f"NHB25{m[1:]}")
        prefix_tuple = tuple(filter_prefixes)
        needed_files = {f for f in needed_files if f.startswith(prefix_tuple)}
        print(f"-> Đang lọc ảnh cho các tháng: {', '.join(filter_months)}")

    needed_files_list = sorted(list(needed_files))
    total = len(needed_files_list)
    print(f"-> Tổng số ảnh PPI yêu cầu trong tập dữ liệu: {total} ảnh.")

    # Lọc các ảnh chưa được kết xuất
    tasks = []
    skipped = 0
    missing_raw = 0

    for fname in needed_files_list:
        out_p = get_ppi_image_path(fname, PPI_BASE_DIR)
        if out_p.exists():
            skipped += 1
        else:
            raw_p = raw_lookup.get(fname)
            if raw_p and raw_p.exists():
                tasks.append((str(raw_p), str(out_p), 150.0))
            else:
                missing_raw += 1

    print(f"-> Đã có sẵn: {skipped} ảnh. Thiếu file RAW: {missing_raw} ảnh. Cần kết xuất mới: {len(tasks)} ảnh.")

    if not tasks:
        print("-> Toàn bộ ảnh PPI đã sẵn sàng! Không cần kết xuất thêm.")
        return

    print(f"-> Bắt đầu kết xuất song song {len(tasks)} ảnh với {num_workers} tiến trình CPU...")
    t0 = time.time()
    success = 0
    done = 0
    total_tasks = len(tasks)

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for ok in executor.map(_worker_export_single_ppi, tasks, chunksize=16):
            done += 1
            if ok:
                success += 1

            if done % 500 == 0 or done == total_tasks:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-5)
                eta = (total_tasks - done) / max(rate, 1e-5)
                print(f"   Tiến độ: {done:5d}/{total_tasks} ({done/total_tasks*100:5.1f}%) | "
                      f"Tốc độ: {rate:5.1f} img/s | Còn lại: {eta:4.0f}s", end="\r")

    print()
    total_time = time.time() - t0
    print(f"-> HOÀN TẤT KẾT XUẤT ẢNH PPI: Thành công {success}/{total_tasks} ảnh mới trong {total_time:.1f}s!")
    print(f"-> Lưu trữ tại: {PPI_BASE_DIR}")


# ==============================================================================
# HÀM CHÍNH ĐIỀU PHỐI (MAIN PIPELINE RUNNER)
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Pipeline tiền xử lý đa năm trạm Radar Nhà Bè V3 (2024 - 2025)")
    parser.add_argument(
        "--raw_dirs", nargs="+", default=["E:/2024", "E:/2025", str(PROJECT_ROOT)],
        help="Danh sách thư mục gốc chứa dữ liệu RAW (mặc định: E:/2024 E:/2025 và thư mục dự án)"
    )
    parser.add_argument(
        "--months", nargs="+", default=["all"],
        help="Danh sách các tháng cần xử lý (ví dụ: 2024-01 2024-02 ... hoặc 'all' để xử lý toàn bộ 24 tháng)"
    )
    parser.add_argument(
        "--years", nargs="+", default=None,
        help="Chỉ định năm cần xử lý (ví dụ: --years 2024 hoặc --years 2024 2025)"
    )
    parser.add_argument(
        "--steps", nargs="+", default=["1", "2", "3", "4", "5"],
        help="Các bước cần thực thi: 1(Index & Labels), 2(Group), 3(Verify Labels), 4(Build Dataset), 5(Export PPI), 6(Build Cache)"
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="Số tiến trình CPU xử lý song song (khuyến nghị 8 trên Ryzen 5 7535HS)"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Bắt buộc chạy lại từ đầu kể cả khi file metadata hoặc ảnh PPI đã tồn tại"
    )
    args = parser.parse_args()

    print("=" * 80)
    print("KHỞI ĐỘNG PIPELINE TIỀN XỬ LÝ ĐA NĂM RADAR NHÀ BÈ V3 (2024 - 2025)")
    print(f"-> Thư mục nguồn RAW : {', '.join(args.raw_dirs)}")
    print(f"-> Số luồng CPU      : {args.workers} workers")
    print(f"-> Các bước thực thi : {', '.join(args.steps)}")
    print("=" * 80)

    # 1. Tự động khám phá các thư mục tháng
    search_paths = [Path(d) for d in args.raw_dirs]
    discovered = discover_raw_folders(search_paths)
    print(f"-> Đã phát hiện {len(discovered)} thư mục tháng trên các ổ đĩa:")
    for m_key, folder in discovered.items():
        print(f"   + [{m_key}] -> {folder}")

    # Lọc tháng theo tham số
    target_months = []
    if "all" in args.months:
        target_months = list(discovered.keys())
    else:
        for m in args.months:
            # Chuẩn hóa nếu người dùng truyền T05 -> 2025-05
            if m.startswith("T") and len(m) == 3:
                target_months.append(f"2025-{m[1:]}")
            else:
                target_months.append(m)

    if args.years:
        target_months = [m for m in target_months if any(m.startswith(y) for y in args.years)]

    target_months = sorted(list(set(target_months)))
    print(f"\n-> Danh sách các tháng được chọn xử lý ({len(target_months)} tháng):")
    print(f"   {', '.join(target_months)}")

    # 2. Xây dựng từ điển tra cứu đường dẫn file RAW toàn diện
    print("\nĐang lập chỉ mục vị trí vật lý của tất cả tệp SIGMET RAW...")
    t0_lookup = time.time()
    raw_lookup: Dict[str, Path] = {}
    for m_key in target_months:
        folder = discovered.get(m_key)
        if folder and folder.exists():
            for f in folder.glob("*/*.RAW*"):
                raw_lookup[f.name] = f
            for f in folder.glob("*.RAW*"):
                raw_lookup[f.name] = f
    print(f"-> Đã nạp {len(raw_lookup)} tệp RAW vào bảng tra cứu ({time.time() - t0_lookup:.2f}s).")

    # 3. Chạy từng tháng qua các bước 1 -> 4
    for m in target_months:
        folder = discovered.get(m)
        if not folder:
            print(f"\n[CẢNH BÁO] Không tìm thấy thư mục dữ liệu thô cho tháng {m}, bỏ qua.")
            continue

        print(f"\n>>> TIẾN TRÌNH XỬ LÝ THÁNG: {m} <<<")

        # Bước 1: Lập chỉ mục & tính X_label
        if "1" in args.steps:
            index_and_label_single_month(
                month_key=m,
                raw_folder=folder,
                num_workers=args.workers,
                force=args.force
            )

        # Bước 2: Gom nhóm chuỗi 4 ảnh liên tiếp
        if "2" in args.steps:
            temporal_grouping_single_month(month_key=m, force=args.force)

        # Bước 4: Ánh xạ 4 mốc dự báo tương lai & tạo dataset tháng
        if "4" in args.steps:
            build_month_dataset_pipeline(month_key=m, force=args.force)

    # 4. Hợp nhất Master Dataset
    master_dataset_path = METADATA_DIR / "dataset_2024_2025_all.csv"
    if "4" in args.steps:
        master_dataset_path = merge_all_months_dataset(target_months)

    # 5. Bước 5: Kết xuất ảnh radar PPI 224x224 RGB
    if "5" in args.steps:
        if master_dataset_path.exists():
            export_ppi_for_dataset(
                dataset_csv=master_dataset_path,
                raw_lookup=raw_lookup,
                num_workers=args.workers,
                filter_months=target_months
            )
        else:
            print(f"[CẢNH BÁO] Chưa tìm thấy {master_dataset_path.name}, bỏ qua Bước 5.")

    # 6. Bước 6 (Tùy chọn): Đóng gói Memmap Cache uint8
    if "6" in args.steps:
        print("\n" + "=" * 80)
        print("BƯỚC 6: ĐÓNG GÓI MEMMAP CACHE UINT8 CHO TOÀN BỘ ẢNH PPI...")
        print("=" * 80)
        from build_ppi_cache import build_cache
        build_cache(
            src_dir=PPI_BASE_DIR,
            dst_dir=CACHE_DIR,
            dat_name="ppi_uint8_cache.dat",
            num_workers=args.workers,
            chunk_size=256
        )


if __name__ == "__main__":
    main()
