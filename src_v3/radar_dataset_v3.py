"""
================================================================================
SRC_V3: DATASET LOADER VỚI ĐỒNG BỘ 4 FRAME & HỖ TRỢ K-FOLD ĐA THÁNG
================================================================================
Mục đích:
- Hỗ trợ nạp cả dữ liệu 1 tháng (dataset_2025-08.csv) và bộ dữ liệu lớn đa tháng
  (dataset_2025_all_months.csv).
- Tự động ánh xạ 5 nhãn chuỗi chữ ('Clear', 'Light rain',...) sang số nguyên (0..4).
- Tích hợp bộ biến đổi đồng bộ chuỗi 4 ảnh (SynchronizedSequenceTransform):
  * Khóa trạng thái ngẫu nhiên (RNG state) để cả 4 ảnh t0, t3, t10, t13 cùng nhận chung
    một góc quay, lật hình học, bảo toàn 100% vector động học chuyển động mây đối lưu.
  * Tích hợp lọc trung vị Median Blur 5x5, Auto Contrast, và chuẩn hóa kênh NRD-1.
- Hỗ trợ Stratified 10-Fold Cross-Validation chuyên nghiệp.
================================================================================
"""
import json
from pathlib import Path
import random
import sys
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageFilter
from sklearn.model_selection import StratifiedKFold
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF

# Thiết lập UTF-8 tránh lỗi encoding console Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PPI_BASE_DIR = PROJECT_ROOT / "outputs" / "ppi"
PPI_LEGACY_DIR = PPI_BASE_DIR / "all_scans"
PPI_CACHE_DIR = PROJECT_ROOT / "outputs" / "ppi_cached"

LABEL_MAPPING = {
    "Clear": 0,
    "Light rain": 1,
    "Moderate rain": 2,
    "Heavy rain": 3,
    "Very heavy rain": 4
}
INV_LABEL_MAPPING = {v: k for k, v in LABEL_MAPPING.items()}

# Tham số chuẩn hóa cố định 3 kênh RGB dùng đồng nhất cho toàn bộ pipeline V3 (NEXRAD & Nhà Bè)
RADAR_MEAN = [0.089, 0.084, 0.126]
RADAR_STD = [0.222, 0.218, 0.283]


class SynchronizedSequenceTransform:
    """
    Áp dụng các phép biến đổi hình học đồng bộ trên chuỗi 4 ảnh radar liên tiếp.
    """
    def __init__(self, is_train: bool = True):
        self.is_train = is_train

    def __call__(self, img_pil_list: List[Image.Image]) -> List[torch.Tensor]:
        tensor_list = []

        # Trong pha huấn luyện, sinh ngẫu nhiên các tham số hình học một lần duy nhất cho cả 4 ảnh
        if self.is_train:
            do_hflip = random.random() > 0.5
            do_vflip = random.random() > 0.5
            rot_angle = random.choice([0, 90, 180, 270]) if random.random() > 0.5 else 0
        else:
            do_hflip = False
            do_vflip = False
            rot_angle = 0

        for img in img_pil_list:
            # 1. Biến đổi hình học đồng bộ
            if do_hflip:
                img = TF.hflip(img)
            if do_vflip:
                img = TF.vflip(img)
            if rot_angle != 0:
                img = TF.rotate(img, rot_angle)

            # 2. Tiền xử lý khí tượng: Median Blur 5x5 & Auto Contrast (chuẩn PIL)
            img_blur = img.filter(ImageFilter.MedianFilter(size=5))
            img_processed = ImageOps.autocontrast(img_blur)

            # 3. Chuyển sang Tensor và chuẩn hóa kênh NRD-1
            tensor = TF.to_tensor(img_processed)  # (3, H, W) trong [0, 1]
            tensor = TF.normalize(tensor, mean=RADAR_MEAN, std=RADAR_STD)
            tensor_list.append(tensor)

        return tensor_list


class RadarSequenceDataset(Dataset):
    """
    Dataset phục vụ nạp chuỗi 4 ảnh radar (ghép thành 12 kênh đầu vào).
    Tự động sử dụng memmap cache (outputs/ppi_cached) nếu tồn tại để tăng tốc đọc và
    loại bỏ nút thắt cổ chai CPU khi áp dụng MedianFilter(5) + Autocontrast.
    """
    def __init__(
        self,
        df: pd.DataFrame,
        is_train: bool = True,
        target_col: str = "target_int",
        use_cache: bool = True,
        cache_dir: Optional[Path] = None,
        cache_dat_name: str = "ppi_uint8_cache.dat",
    ):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train
        self.target_col = target_col
        self.transform = SynchronizedSequenceTransform(is_train=is_train)

        resolved_cache_dir = Path(cache_dir) if cache_dir is not None else PPI_CACHE_DIR
        self.use_memmap = False
        self._mmap = None
        self.cache_dat_path = resolved_cache_dir / cache_dat_name
        self.cache_shape = None
        self.cached_indices = None
        self.targets = self.df[target_col].to_numpy(dtype=np.int64)
        self._mean_12 = torch.tensor(RADAR_MEAN * 4, dtype=torch.float32).view(12, 1, 1)
        self._std_12 = torch.tensor(RADAR_STD * 4, dtype=torch.float32).view(12, 1, 1)

        index_path = resolved_cache_dir / "ppi_index.json"
        if use_cache and index_path.exists() and self.cache_dat_path.exists():
            if "file_t0" in self.df.columns:
                col_names = ["file_t0", "file_t3", "file_t10", "file_t13"]
            elif "img0_path" in self.df.columns:
                col_names = ["img0_path", "img1_path", "img2_path", "img3_path"]
            else:
                col_names = None

            if col_names is not None:
                with open(index_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                stem_to_idx = meta["stem_to_idx"]
                n_rows = len(self.df)
                idx_mat = np.empty((n_rows, 4), dtype=np.int64)
                all_found = True
                for j, col in enumerate(col_names):
                    col_vals = self.df[col].tolist()
                    for i, v in enumerate(col_vals):
                        st = Path(v).stem
                        mapped = stem_to_idx.get(st, -1)
                        if mapped < 0:
                            all_found = False
                            break
                        idx_mat[i, j] = mapped
                    if not all_found:
                        break

                if all_found:
                    self.cache_shape = tuple(meta["shape"])
                    self.cached_indices = idx_mat
                    self.use_memmap = True

    def __len__(self) -> int:
        return len(self.df)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_mmap"] = None
        return state

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if self.use_memmap:
            if self._mmap is None:
                self._mmap = np.memmap(self.cache_dat_path, dtype=np.uint8, mode="r", shape=self.cache_shape)
            idxs = self.cached_indices[idx]
            arr = np.array(self._mmap[idxs], copy=True).reshape(12, 224, 224)
            stacked_tensor = torch.from_numpy(arr).to(torch.float32).div_(255.0)
            stacked_tensor.sub_(self._mean_12).div_(self._std_12)

            if self.is_train:
                do_hflip = random.random() > 0.5
                do_vflip = random.random() > 0.5
                rot_angle = random.choice([0, 90, 180, 270]) if random.random() > 0.5 else 0
                if do_hflip:
                    stacked_tensor = torch.flip(stacked_tensor, dims=[-1])
                if do_vflip:
                    stacked_tensor = torch.flip(stacked_tensor, dims=[-2])
                if rot_angle != 0:
                    stacked_tensor = torch.rot90(stacked_tensor, k=rot_angle // 90, dims=(-2, -1))
                if do_hflip or do_vflip or rot_angle != 0:
                    stacked_tensor = stacked_tensor.contiguous()

            return stacked_tensor, int(self.targets[idx])

        row = self.df.iloc[idx]

        # Xác định tên 4 file ảnh đầu vào (hỗ trợ cả chuẩn trạm Nhà Bè lẫn NEXRAD)
        if "file_t0" in row:
            fnames = [
                row["file_t0"],
                row["file_t3"],
                row["file_t10"],
                row["file_t13"]
            ]
        elif "img0_path" in row:
            fnames = [
                row["img0_path"],
                row["img1_path"],
                row["img2_path"],
                row["img3_path"]
            ]
        else:
            raise KeyError(f"Không tìm thấy các cột ảnh hợp lệ trong dữ liệu. Các cột hiện có: {list(row.index)}")

        images = []
        for fn in fnames:
            fn_path = Path(fn)
            p = None
            if fn_path.is_absolute() and fn_path.exists():
                p = fn_path
            elif (PROJECT_ROOT / fn_path).exists():
                p = PROJECT_ROOT / fn_path
            else:
                stem = fn_path.stem
                img_name = stem + ".png"

                # 1. Cấu trúc chuẩn phân cấp theo tháng và ngày: outputs/ppi/YYYY-MM/DD/img_name
                if stem.startswith("NHB") and len(stem) >= 9:
                    year = f"20{stem[3:5]}"
                    month = stem[5:7]
                    day = stem[7:9]
                    hierarchical_p = PPI_BASE_DIR / f"{year}-{month}" / day / img_name
                    if hierarchical_p.exists():
                        p = hierarchical_p

                # 2. Fallback cấu trúc phẳng: outputs/ppi/img_name
                if p is None:
                    flat_p = PPI_BASE_DIR / img_name
                    if flat_p.exists():
                        p = flat_p

                # 3. Fallback thư mục all_scans cũ (nếu có)
                if p is None:
                    legacy_p = PPI_LEGACY_DIR / img_name
                    if legacy_p.exists():
                        p = legacy_p

            if p is None or not p.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy file ảnh PPI: '{fn}'. "
                    f"Đã kiểm tra tại: {PROJECT_ROOT / fn_path}, {PPI_BASE_DIR}/YYYY-MM/DD/ và {PPI_BASE_DIR}"
                )

            img = Image.open(p).convert("RGB")
            if img.size != (224, 224):
                img = img.resize((224, 224), Image.Resampling.BILINEAR)
            images.append(img)

        # Biến đổi đồng bộ 4 ảnh
        tensors = self.transform(images)
        # Ghép nối theo chiều kênh: (4 x 3 = 12 channels)
        stacked_tensor = torch.cat(tensors, dim=0)

        target = int(row[self.target_col])
        return stacked_tensor, target


def compute_smoothed_class_weights(df: pd.DataFrame, target_col: str = "target_int", num_classes: int = 5) -> torch.Tensor:
    """
    Tính trọng số cân bằng lớp làm mượt bằng căn bậc hai: w_c = sqrt(N_max / N_c).
    """
    counts = np.zeros(num_classes, dtype=np.float32)
    val_counts = df[target_col].value_counts().to_dict()
    for c in range(num_classes):
        counts[c] = val_counts.get(c, 1.0)

    counts = np.maximum(counts, 1.0)
    max_c = np.max(counts)
    weights = np.sqrt(max_c / counts)
    weights = np.clip(weights, 0.5, 4.0)
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def get_v3_kfold_loaders(
    fold_idx: int = 0,
    k: int = 10,
    horizon: str = "2h",
    batch_size: int = 12,
    num_workers: int = 0,
    metadata_csv: Path | str = None
) -> Tuple[DataLoader, DataLoader, List[int], torch.Tensor]:
    """
    Khởi tạo DataLoader phân tầng K-Fold cho trạm Nhà Bè mốc thời gian chỉ định.
    """
    if metadata_csv is None:
        full_24m_csv = PROJECT_ROOT / "outputs" / "metadata" / "dataset_2024_2025_all.csv"
        all_months_csv = PROJECT_ROOT / "outputs" / "metadata" / "dataset_2025_all_months.csv"
        month8_csv = PROJECT_ROOT / "outputs" / "metadata" / "dataset_2025-08.csv"
        if full_24m_csv.exists():
            metadata_csv = full_24m_csv
        elif all_months_csv.exists():
            metadata_csv = all_months_csv
        else:
            metadata_csv = month8_csv

    metadata_csv = Path(metadata_csv)
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Chưa tìm thấy metadata CSV: {metadata_csv}")

    df = pd.read_csv(metadata_csv)
    raw_target_col = f"label_{horizon}"
    if raw_target_col not in df.columns:
        raise ValueError(f"Không tìm thấy cột {raw_target_col} trong {metadata_csv.name}")

    # Lọc bỏ NaN
    df = df.dropna(subset=[raw_target_col]).reset_index(drop=True)

    # Chuyển đổi nhãn chuỗi sang nhãn số
    if df[raw_target_col].dtype == object or isinstance(df[raw_target_col].iloc[0], str):
        df["target_int"] = df[raw_target_col].map(LABEL_MAPPING)
    else:
        df["target_int"] = df[raw_target_col].astype(int)

    # Loại bỏ mẫu nhãn không hợp lệ (nếu có)
    df = df.dropna(subset=["target_int"]).reset_index(drop=True)
    df["target_int"] = df["target_int"].astype(int)

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    splits = list(skf.split(df, df["target_int"]))

    train_idx, val_idx = splits[fold_idx]
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    class_weights = compute_smoothed_class_weights(train_df, target_col="target_int")

    train_dataset = RadarSequenceDataset(train_df, is_train=True, target_col="target_int")
    val_dataset = RadarSequenceDataset(val_df, is_train=False, target_col="target_int")
    if train_dataset.use_memmap:
        print(f"-> [Tăng tốc Memmap Cache] Đã kích hoạt bộ đệm siêu tốc cho {len(train_dataset)} mẫu Train + {len(val_dataset)} mẫu Val (num_workers={num_workers}).")

    loader_extra = {}
    if num_workers > 0:
        loader_extra["persistent_workers"] = True
        loader_extra["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        **loader_extra
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        **loader_extra
    )

    return train_loader, val_loader, val_idx.tolist(), class_weights
