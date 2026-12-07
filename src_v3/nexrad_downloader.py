"""
================================================================================
SRC_V3: TẢI & TIỀN XỬ LÝ DỮ LIỆU NOAA NEXRAD LEVEL II QUY MÔ LỚN (AWS OPEN DATA)
================================================================================
Cải tiến phiên bản V2 (đồng nhất 100% miền dữ liệu & nhãn với trạm Nhà Bè + tối ưu đa luồng):
1. Đồng bộ công thức X_label chuẩn preprocess_pipeline.py:
   - Giữ toàn bộ gate phản xạ hợp lệ không bị mask (không cắt ngưỡng >= 0 dBZ),
     giới hạn cự ly <= 300.0 km (tương ứng Long Range 299.4 km của trạm Nhà Bè).
2. Đồng bộ chuẩn hiển thị PPI 224x224 RGB:
   - Sweep 0 (0.5 độ), thang màu NWSRef với vmin=-10, vmax=70, xlim/ylim=(-150, 150) km.
3. Khớp nhãn tương lai theo đúng hạn dự báo (+0h, +1h, +2h) giống Nhà Bè:
   - Chuỗi 4 khung liên tiếp -> dự báo trạng thái thời tiết sau +2h (kèm +0h, +1h).
4. Đường ống hiệu năng cao + Auto-Resume:
   - Tải AWS S3 đa luồng (threads=12) chạy gối đầu (prefetch) song song với
     ProcessPoolExecutor cố định đọc duy nhất Sweep 0 (scans=[0], include_fields=['reflectivity']).
   - Xóa file RAW ngay sau khi kết xuất PNG, lưu checkpoint sau mỗi lô.

VÍ DỤ CHẠY:
-----------
python src_v3/nexrad_downloader.py --preset tropical_medium --stride 2 --workers 8 --threads 12
================================================================================
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LABEL_MAPPING = {
    "Clear": 0,
    "Light rain": 1,
    "Moderate rain": 2,
    "Heavy rain": 3,
    "Very heavy rain": 4,
}

# Bộ ngày đa trạm nhiệt đới (4 trạm x 11 ngày = 44 station-days -> ~11.000-12.500 quét -> ~5.500-6.500 chuỗi)
TROPICAL_MEDIUM_SCHEDULE: Dict[str, List[str]] = {
    "TJUA": [
        "2024-08-13", "2024-08-14", "2024-08-15", "2024-08-16",
        "2025-08-01", "2025-08-02", "2025-08-14", "2025-08-15",
        "2025-08-16", "2025-09-05", "2025-09-06",
    ],
    "KAMX": [
        "2024-09-25", "2024-09-26", "2024-09-27",
        "2024-10-08", "2024-10-09", "2024-10-10",
        "2025-07-15", "2025-07-16", "2025-08-01",
        "2025-08-02", "2025-08-20",
    ],
    "KBYX": [
        "2024-09-25", "2024-09-26", "2024-09-27",
        "2024-10-08", "2024-10-09", "2024-10-10",
        "2025-08-05", "2025-08-06", "2025-08-07",
        "2025-09-12", "2025-09-13",
    ],
    "PGUA": [
        "2024-09-09", "2024-09-10", "2024-09-11", "2024-09-12",
        "2025-08-01", "2025-08-02", "2025-08-03",
        "2025-09-10", "2025-09-11", "2025-10-05", "2025-10-06",
    ],
}

# Bộ ngày SIÊU LỚN đa trạm nhiệt đới (6 trạm x 36 ngày = 216 station-days -> ~60.000-65.000 quét -> ~30.000-35.000 chuỗi)
# Tự động kế thừa toàn bộ 12.054 ảnh đã tải ở outputs/nexrad_v2, chỉ tải tiếp các ngày mới
TROPICAL_XLARGE_SCHEDULE: Dict[str, List[str]] = {
    # 1. San Juan, Puerto Rico (Bão Ernesto 2024, Erin 2025, Tropical waves mùa hè)
    "TJUA": [
        # 11 ngày cũ đã có sẵn:
        "2024-08-13", "2024-08-14", "2024-08-15", "2024-08-16",
        "2025-08-01", "2025-08-02", "2025-08-14", "2025-08-15",
        "2025-08-16", "2025-09-05", "2025-09-06",
        # 25 ngày bổ sung mới:
        "2024-08-10", "2024-08-11", "2024-08-12", "2024-08-17", "2024-08-18", "2024-08-19",
        "2024-08-20", "2024-09-01", "2024-09-02", "2024-09-03", "2024-09-15", "2024-09-16",
        "2024-09-17", "2024-09-18", "2025-08-03", "2025-08-04", "2025-08-05", "2025-08-06",
        "2025-08-07", "2025-08-08", "2025-08-17", "2025-08-18", "2025-09-01", "2025-09-02",
        "2025-09-07",
    ],
    # 2. Miami, Florida (Bão Helene 2024, Milton 2024, đối lưu mùa mưa ẩm Florida)
    "KAMX": [
        # 11 ngày cũ đã có sẵn:
        "2024-09-25", "2024-09-26", "2024-09-27",
        "2024-10-08", "2024-10-09", "2024-10-10",
        "2025-07-15", "2025-07-16", "2025-08-01",
        "2025-08-02", "2025-08-20",
        # 25 ngày bổ sung mới:
        "2024-08-03", "2024-08-04", "2024-08-05", "2024-08-06", "2024-09-20", "2024-09-21",
        "2024-09-22", "2024-09-23", "2024-09-24", "2024-09-28", "2024-09-29", "2024-09-30",
        "2024-10-01", "2024-10-02", "2024-10-03", "2024-10-04", "2024-10-05", "2024-10-06",
        "2024-10-07", "2025-07-10", "2025-07-11", "2025-07-12", "2025-07-17", "2025-07-18",
        "2025-08-21",
    ],
    # 3. Key West, Florida (Dông biển đối lưu mạnh, rìa bão Vịnh Mexico)
    "KBYX": [
        # 11 ngày cũ đã có sẵn:
        "2024-09-25", "2024-09-26", "2024-09-27",
        "2024-10-08", "2024-10-09", "2024-10-10",
        "2025-08-05", "2025-08-06", "2025-08-07",
        "2025-09-12", "2025-09-13",
        # 25 ngày bổ sung mới:
        "2024-08-01", "2024-08-02", "2024-08-03", "2024-08-04", "2024-09-20", "2024-09-21",
        "2024-09-22", "2024-09-23", "2024-09-24", "2024-09-28", "2024-09-29", "2024-09-30",
        "2024-10-01", "2024-10-02", "2024-10-03", "2024-10-04", "2024-10-05", "2024-10-06",
        "2024-10-07", "2024-10-11", "2024-10-12", "2025-08-08", "2025-08-09", "2025-09-10",
        "2025-09-11",
    ],
    # 4. Guam, Tây Thái Bình Dương (Xoáy thuận nhiệt đới, gió mùa ẩm xích đạo)
    "PGUA": [
        # 11 ngày cũ đã có sẵn:
        "2024-09-09", "2024-09-10", "2024-09-11", "2024-09-12",
        "2025-08-01", "2025-08-02", "2025-08-03",
        "2025-09-10", "2025-09-11", "2025-10-05", "2025-10-06",
        # 25 ngày bổ sung mới:
        "2024-09-01", "2024-09-02", "2024-09-03", "2024-09-04", "2024-09-05", "2024-09-06",
        "2024-09-07", "2024-09-08", "2024-09-13", "2024-09-14", "2024-09-15", "2024-09-16",
        "2024-10-01", "2024-10-02", "2024-10-03", "2024-10-04", "2024-10-07", "2024-10-08",
        "2025-08-04", "2025-08-05", "2025-08-06", "2025-09-01", "2025-09-02", "2025-10-07",
        "2025-10-08",
    ],
    # 5. Houston / Galveston, Texas (Bão Beryl 2024, Francine 2024, áp thấp Vịnh Mexico)
    "KHGX": [
        "2024-07-06", "2024-07-07", "2024-07-08", "2024-07-09", "2024-07-10", "2024-07-11",
        "2024-07-20", "2024-07-21", "2024-07-22", "2024-07-23", "2024-07-24", "2024-08-15",
        "2024-08-16", "2024-08-17", "2024-08-18", "2024-08-19", "2024-08-20", "2024-09-08",
        "2024-09-09", "2024-09-10", "2024-09-11", "2024-09-12", "2024-09-13", "2025-06-15",
        "2025-06-16", "2025-06-17", "2025-06-18", "2025-07-05", "2025-07-06", "2025-07-07",
        "2025-07-08", "2025-07-09", "2025-07-10", "2025-08-10", "2025-08-11", "2025-08-12",
    ],
    # 6. Tampa Bay, Florida (Thủ phủ dông sét Bắc Mỹ, Bão Debby, bão Helene, dông nhiệt chiều)
    "KTBW": [
        "2024-08-03", "2024-08-04", "2024-08-05", "2024-08-06", "2024-08-07", "2024-08-08",
        "2024-08-09", "2024-09-23", "2024-09-24", "2024-09-25", "2024-09-26", "2024-09-27",
        "2024-10-06", "2024-10-07", "2024-10-08", "2024-10-09", "2024-10-10", "2024-10-11",
        "2025-07-15", "2025-07-16", "2025-07-17", "2025-07-18", "2025-07-19", "2025-07-20",
        "2025-08-10", "2025-08-11", "2025-08-12", "2025-08-13", "2025-08-14", "2025-08-15",
        "2025-08-16", "2025-08-17", "2025-09-05", "2025-09-06", "2025-09-07", "2025-09-08",
    ],
}


def calculate_weighted_reflectivity(
    reflectivity_matrix,
    rng_km: Optional[np.ndarray] = None,
    max_range_km: float = 300.0,
) -> float:
    sub = reflectivity_matrix
    if rng_km is not None and max_range_km is not None:
        mask = rng_km <= max_range_km
        if np.any(mask):
            sub = reflectivity_matrix[:, mask]

    if np.ma.is_masked(sub):
        valid_vals = sub.compressed()
    else:
        valid_vals = sub[~np.isnan(sub)]

    if len(valid_vals) == 0:
        return 0.0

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


def assign_weather_class(x_label: float) -> Tuple[int, str]:
    if x_label < 30.0:
        return 0, "Clear"
    elif x_label < 40.0:
        return 1, "Light rain"
    elif x_label < 47.5:
        return 2, "Moderate rain"
    elif x_label < 55.0:
        return 3, "Heavy rain"
    else:
        return 4, "Very heavy rain"


def _process_single_raw_file(task: Tuple[str, str, str, str, float, float]) -> Optional[Dict]:
    raw_path_str, out_png_str, station, scan_time_iso, max_label_km, plot_range_km = task
    raw_path = Path(raw_path_str)
    out_png = Path(out_png_str)

    try:
        import warnings
        warnings.filterwarnings("ignore")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image
        import pyart

        try:
            radar = pyart.io.read_nexrad_archive(
                str(raw_path),
                scans=[0],
                include_fields=["reflectivity"],
            )
            ref_field = "reflectivity"
        except Exception:
            radar_full = pyart.io.read_nexrad_archive(str(raw_path))
            ref_field = None
            for candidate in ["reflectivity", "Reflectivity", "REF", "total_power"]:
                if candidate in radar_full.fields:
                    ref_field = candidate
                    break
            if ref_field is None:
                return None
            radar = radar_full.extract_sweeps([0])
            del radar_full

        if ref_field not in radar.fields:
            return None

        refl = radar.fields[ref_field]["data"]
        rng_km = radar.range["data"] / 1000.0
        xlabel = calculate_weighted_reflectivity(refl, rng_km=rng_km, max_range_km=max_label_km)
        cls_idx, cls_name = assign_weather_class(xlabel)

        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(2.24, 2.24), dpi=100, facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1], facecolor="white")
        ax.axis("off")

        display = pyart.graph.RadarDisplay(radar)
        display.plot_ppi(
            ref_field,
            sweep=0,
            vmin=-10,
            vmax=70,
            cmap="NWSRef",
            colorbar_flag=False,
            title_flag=False,
            ax=ax,
        )
        display.set_limits(
            xlim=(-plot_range_km, plot_range_km),
            ylim=(-plot_range_km, plot_range_km),
            ax=ax,
        )

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        rgb = rgba[:, :, :3]
        plt.close(fig)

        Image.fromarray(rgb, mode="RGB").save(out_png)

        rel_path = str(out_png.relative_to(PROJECT_ROOT)).replace("\\", "/")
        return {
            "station": station,
            "scan_time": scan_time_iso,
            "filename": out_png.name,
            "relative_path": rel_path,
            "weighted_dbz": round(xlabel, 4),
            "class_id": cls_idx,
            "weather_class": cls_name,
        }
    except Exception:
        return None
    finally:
        if raw_path.exists():
            try:
                raw_path.unlink()
            except Exception:
                pass


def _download_batch(conn, batch, raw_temp_dir: Path, threads: int):
    try:
        return conn.download(batch, str(raw_temp_dir), threads=threads)
    except Exception as e:
        print(f"   [Cảnh báo] Lỗi tải lô AWS S3: {e}", flush=True)
        return None


def download_station_dates(
    station: str,
    date_list: List[str],
    base_dir: Path,
    executor: ProcessPoolExecutor,
    batch_size: int = 24,
    threads: int = 12,
    max_scans: Optional[int] = None,
) -> Path:
    import nexradaws

    st_dir = base_dir / station.upper()
    ppi_dir = st_dir / "ppi"
    raw_temp_dir = st_dir / "raw_temp"
    scans_csv = st_dir / f"scans_{station.upper()}.csv"
    ppi_dir.mkdir(parents=True, exist_ok=True)
    raw_temp_dir.mkdir(parents=True, exist_ok=True)

    existing_records: Dict[str, Dict] = {}
    if scans_csv.exists():
        old_df = pd.read_csv(scans_csv)
        for row in old_df.to_dict("records"):
            png_full = PROJECT_ROOT / row["relative_path"]
            if png_full.exists():
                existing_records[row["filename"]] = row

    print("=" * 80, flush=True)
    print(f"[NEXRAD V2] TRẠM {station} | Số ngày: {len(date_list)} | Đã có sẵn: {len(existing_records)} ảnh", flush=True)
    print("=" * 80, flush=True)

    conn = nexradaws.NexradAwsInterface()

    # Thu thập danh sách toàn bộ file pending của tất cả ngày trước để chạy gối đầu liền mạch
    all_pending = []
    for date_str in date_list:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        start = datetime(dt.year, dt.month, dt.day, 0, 0)
        end = datetime(dt.year, dt.month, dt.day, 23, 59)
        try:
            avail = conn.get_avail_scans_in_range(start, end, station)
        except Exception as e:
            print(f"-> [{station} {date_str}] Lỗi truy vấn AWS S3: {e}", flush=True)
            continue

        valid_scans = [s for s in avail if not s.filename.endswith("_MDM")]
        new_cnt = 0
        for s in valid_scans:
            fname = f"{station}_{s.scan_time.strftime('%Y%m%d_%H%M%S')}.png"
            if fname in existing_records and (ppi_dir / fname).exists():
                continue
            all_pending.append(s)
            new_cnt += 1
        print(f"-> [{station} {date_str}] AWS có {len(valid_scans):3d} quét | Cần tải mới: {new_cnt:3d}", flush=True)

    if max_scans is not None:
        need_more = max(0, max_scans - len(existing_records))
        all_pending = all_pending[:need_more]

    if not all_pending:
        print(f"-> Trạm {station}: Đã có đủ {len(existing_records)} ảnh, bỏ qua tải mới.", flush=True)
        return scans_csv

    batches = [all_pending[i : i + batch_size] for i in range(0, len(all_pending), batch_size)]
    print(f"-> Tổng cộng cần xử lý: {len(all_pending)} quét ({len(batches)} lô, prefetch S3 song song)...", flush=True)

    done_pending = 0
    with ThreadPoolExecutor(max_workers=1) as dl_pool:
        next_future = dl_pool.submit(_download_batch, conn, batches[0], raw_temp_dir, threads)

        for idx, _ in enumerate(batches):
            t_batch = time.time()
            dl_res = next_future.result()

            # Kích hoạt tải lô kế tiếp ngay lập tức trong khi CPU xử lý lô hiện tại
            if idx + 1 < len(batches):
                next_future = dl_pool.submit(_download_batch, conn, batches[idx + 1], raw_temp_dir, threads)

            if dl_res is None or not dl_res.success:
                done_pending += len(batches[idx])
                continue

            tasks = []
            for local_file in dl_res.success:
                lf_path = Path(local_file.filepath)
                scan_time = getattr(local_file, "scan_time", None)
                if scan_time is None:
                    try:
                        stem_parts = lf_path.stem.split("_")
                        ymd = stem_parts[0][4:]
                        hms = stem_parts[1]
                        scan_time = datetime.strptime(ymd + hms, "%Y%m%d%H%M%S")
                    except Exception:
                        continue
                out_png = ppi_dir / f"{station}_{scan_time.strftime('%Y%m%d_%H%M%S')}.png"
                tasks.append((
                    str(lf_path),
                    str(out_png),
                    station,
                    scan_time.strftime("%Y-%m-%d %H:%M:%S"),
                    300.0,
                    150.0,
                ))

            added = 0
            for res in executor.map(_process_single_raw_file, tasks):
                if res is not None:
                    existing_records[res["filename"]] = res
                    added += 1

            done_pending += len(batches[idx])
            df_save = (
                pd.DataFrame(list(existing_records.values()))
                .sort_values("scan_time")
                .reset_index(drop=True)
            )
            df_save.to_csv(scans_csv, index=False)

            dt_sec = time.time() - t_batch
            print(
                f"   [{station}] Lô {idx+1:3d}/{len(batches):3d} ({done_pending:4d}/{len(all_pending):4d}) "
                f"+{added:2d} ảnh PPI ({dt_sec:4.1f}s) | Tổng trạm: {len(existing_records)}",
                flush=True,
            )

    for leftover in raw_temp_dir.glob("*"):
        try:
            leftover.unlink()
        except Exception:
            pass

    if existing_records:
        df_final = (
            pd.DataFrame(list(existing_records.values()))
            .sort_values("scan_time")
            .reset_index(drop=True)
        )
        df_final.to_csv(scans_csv, index=False)
        print(f"-> Hoàn tất trạm {station}: {len(df_final)} ảnh PPI -> {scans_csv.name}", flush=True)
        print(df_final["weather_class"].value_counts().to_string(), flush=True)
    return scans_csv


def build_sequences_for_station(
    scans_csv: Path,
    stride: int = 2,
    target_horizon_hours: int = 2,
    tolerance_min: float = 8.0,
) -> pd.DataFrame:
    if not scans_csv.exists():
        return pd.DataFrame()

    df = pd.read_csv(scans_csv, parse_dates=["scan_time"]).sort_values("scan_time").reset_index(drop=True)
    if len(df) < 10:
        return pd.DataFrame()

    ts_ns = df["scan_time"].to_numpy(dtype="datetime64[ns]")
    rows = []
    i = 0
    n = len(df)

    while i + 3 < n:
        t0 = df.loc[i, "scan_time"]
        t1 = df.loc[i + 1, "scan_time"]
        t2 = df.loc[i + 2, "scan_time"]
        t3 = df.loc[i + 3, "scan_time"]

        diffs = [
            (t1 - t0).total_seconds() / 60.0,
            (t2 - t1).total_seconds() / 60.0,
            (t3 - t2).total_seconds() / 60.0,
        ]
        if not all(2.5 <= d <= 12.0 for d in diffs):
            i += 1
            continue

        horizons = {
            "0h": t3,
            "1h": t0 + timedelta(hours=1),
            "2h": t0 + timedelta(hours=2),
            "3h": t0 + timedelta(hours=3),
        }
        matched = {}
        ok_main = True

        for h_name, tgt_t in horizons.items():
            if h_name == "0h":
                matched[h_name] = df.loc[i + 3]
                continue
            tgt_ns = np.datetime64(tgt_t)
            abs_diff_min = np.abs((ts_ns - tgt_ns).astype("timedelta64[s]").astype(np.float64)) / 60.0
            best_idx = int(np.argmin(abs_diff_min))
            if abs_diff_min[best_idx] <= tolerance_min:
                matched[h_name] = df.loc[best_idx]
            else:
                if h_name == f"{target_horizon_hours}h":
                    ok_main = False
                matched[h_name] = None

        if not ok_main:
            i += 1
            continue

        main_tgt = matched[f"{target_horizon_hours}h"]
        rows.append({
            "station": df.loc[i, "station"],
            "t0_time": t0.strftime("%Y-%m-%d %H:%M:%S"),
            "img0_path": df.loc[i, "relative_path"],
            "img1_path": df.loc[i + 1, "relative_path"],
            "img2_path": df.loc[i + 2, "relative_path"],
            "img3_path": df.loc[i + 3, "relative_path"],
            "label_0h": matched["0h"]["weather_class"] if matched["0h"] is not None else None,
            "dbz_0h": matched["0h"]["weighted_dbz"] if matched["0h"] is not None else None,
            "label_1h": matched["1h"]["weather_class"] if matched["1h"] is not None else None,
            "dbz_1h": matched["1h"]["weighted_dbz"] if matched["1h"] is not None else None,
            "label_2h": matched["2h"]["weather_class"] if matched["2h"] is not None else None,
            "dbz_2h": matched["2h"]["weighted_dbz"] if matched["2h"] is not None else None,
            "label_3h": matched["3h"]["weather_class"] if matched["3h"] is not None else None,
            "dbz_3h": matched["3h"]["weighted_dbz"] if matched["3h"] is not None else None,
            "target_xlabel": main_tgt["weighted_dbz"],
            "target_class": int(main_tgt["class_id"]),
            "target_class_name": main_tgt["weather_class"],
        })
        i += stride

    return pd.DataFrame(rows)


def merge_station_datasets(
    stations: List[str],
    base_dir: Path,
    out_csv: Path,
    stride: int = 2,
    target_horizon_hours: int = 2,
) -> Path:
    dfs = []
    for st in stations:
        scans_csv = base_dir / st.upper() / f"scans_{st.upper()}.csv"
        st_df = build_sequences_for_station(
            scans_csv,
            stride=stride,
            target_horizon_hours=target_horizon_hours,
        )
        if len(st_df) > 0:
            print(f"-> Trạm {st}: đóng góp {len(st_df)} chuỗi (mục tiêu +{target_horizon_hours}h)", flush=True)
            dfs.append(st_df)
        else:
            print(f"-> [Cảnh báo] Trạm {st} chưa tạo được chuỗi hợp lệ nào.", flush=True)

    if not dfs:
        raise RuntimeError("Không có chuỗi NEXRAD hợp lệ nào để gộp!")

    master = pd.concat(dfs, ignore_index=True)
    master.insert(0, "global_id", range(1, len(master) + 1))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(out_csv, index=False)

    print("\n" + "=" * 80, flush=True)
    print(f"HOÀN THÀNH ĐÓNG GÓI MASTER DATASET NEXRAD V2: {out_csv}", flush=True)
    print(f"-> Tổng số chuỗi 4 ảnh hợp lệ : {len(master)}", flush=True)
    print(f"-> Số trạm đóng góp          : {master['station'].nunique()} ({', '.join(master['station'].unique())})", flush=True)
    print(f"\nPhân bố 5 lớp mục tiêu (+{target_horizon_hours}h):", flush=True)
    vc = master["target_class_name"].value_counts()
    for name, cnt in vc.items():
        print(f"   - {name:16s}: {cnt:5d} ({cnt / len(master) * 100:5.2f}%)", flush=True)
    if "label_0h" in master.columns:
        print("\nPhân bố tham chiếu (+0h):", flush=True)
        print(master["label_0h"].value_counts().to_string(), flush=True)
    print("=" * 80, flush=True)
    return out_csv


def main():
    parser = argparse.ArgumentParser(description="Tải và đóng gói dữ liệu NOAA NEXRAD V2 chuẩn hóa theo Nhà Bè")
    parser.add_argument("--preset", type=str, default="tropical_xlarge", choices=["tropical_medium", "tropical_xlarge"], help="Bộ lịch đa trạm thiết kế sẵn (tropical_xlarge: ~30.000-35.000 chuỗi)")
    parser.add_argument("--station", type=str, default="TJUA", help="Mã 1 trạm nếu không dùng --preset")
    parser.add_argument("--dates", nargs="+", default=["2024-08-14"], help="Danh sách ngày YYYY-MM-DD nếu chạy 1 trạm")
    parser.add_argument("--batch_size", type=int, default=24, help="Số file tải song song mỗi lô AWS S3")
    parser.add_argument("--threads", type=int, default=12, help="Số luồng tải AWS S3")
    parser.add_argument("--workers", type=int, default=8, help="Số tiến trình CPU xử lý Py-ART & vẽ PPI")
    parser.add_argument("--stride", type=int, default=2, help="Bước trượt khi đóng gói chuỗi (2 ~ 10 phút, stride=1 để dày đặc gấp đôi)")
    parser.add_argument("--target_hours", type=int, default=2, choices=[0, 1, 2, 3], help="Hạn dự báo mục tiêu chính khi đóng gói (mặc định: +2h)")
    parser.add_argument("--max_scans_per_station", type=int, default=None, help="Giới hạn số ảnh mỗi trạm (tuỳ chọn)")
    parser.add_argument("--out_csv", type=str, default="outputs/metadata/nexrad_v2_dataset.csv", help="File CSV đầu ra")
    parser.add_argument("--skip_download", action="store_true", help="Chỉ đóng gói lại CSV từ các ảnh đã tải")
    args = parser.parse_args()

    base_dir = PROJECT_ROOT / "outputs" / "nexrad_v2"
    base_dir.mkdir(parents=True, exist_ok=True)
    out_csv = Path(args.out_csv) if Path(args.out_csv).is_absolute() else PROJECT_ROOT / args.out_csv

    if args.preset == "tropical_xlarge":
        schedule = TROPICAL_XLARGE_SCHEDULE
    elif args.preset == "tropical_medium":
        schedule = TROPICAL_MEDIUM_SCHEDULE
    else:
        schedule = {args.station.upper(): args.dates}

    if not args.skip_download:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for st, dlist in schedule.items():
                download_station_dates(
                    station=st,
                    date_list=dlist,
                    base_dir=base_dir,
                    executor=executor,
                    batch_size=args.batch_size,
                    threads=args.threads,
                    max_scans=args.max_scans_per_station,
                )

    merge_station_datasets(
        stations=list(schedule.keys()),
        base_dir=base_dir,
        out_csv=out_csv,
        stride=args.stride,
        target_horizon_hours=args.target_hours,
    )


if __name__ == "__main__":
    main()
