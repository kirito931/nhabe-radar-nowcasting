"""Build uint8 memory-mapped cache for PPI images (5x5 median filter + autocontrast)."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image, ImageFilter, ImageOps

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PPI_BASE_DIR = PROJECT_ROOT / "outputs" / "ppi"
CACHE_DIR = PROJECT_ROOT / "outputs" / "ppi_cached"


def _process_chunk(chunk_items):
    """Xử lý 1 lô ảnh (start_idx, list[str paths]) trả về mảng uint8 (B, 3, 224, 224)."""
    start_idx, paths = chunk_items
    out_arr = np.empty((len(paths), 3, 224, 224), dtype=np.uint8)
    for i, p_str in enumerate(paths):
        with Image.open(p_str) as raw_im:
            img = raw_im.convert("RGB")
            if img.size != (224, 224):
                img = img.resize((224, 224), Image.Resampling.BILINEAR)
            img_blur = img.filter(ImageFilter.MedianFilter(size=5))
            img_proc = ImageOps.autocontrast(img_blur)
            out_arr[i] = np.asarray(img_proc, dtype=np.uint8).transpose(2, 0, 1)
    return start_idx, out_arr


def build_cache(
    src_dir: Path = PPI_BASE_DIR,
    dst_dir: Path = CACHE_DIR,
    dat_name: str = "ppi_uint8_cache.dat",
    num_workers: int = 8,
    chunk_size: int = 256,
):
    t0 = time.time()
    dst_dir.mkdir(parents=True, exist_ok=True)
    dat_path = dst_dir / dat_name
    tmp_dat_path = dst_dir / f"{dat_name}.tmp"
    index_path = dst_dir / "ppi_index.json"

    print(f"[INFO] Scanning PPI images in: {src_dir}")
    all_paths = sorted(src_dir.rglob("*.png"), key=lambda p: p.stem)
    n_imgs = len(all_paths)
    if n_imgs == 0:
        raise RuntimeError(f"No PNG images found in {src_dir}")

    est_gb = n_imgs * 3 * 224 * 224 / (1024 ** 3)
    print(f"[INFO] Found {n_imgs} images (estimated uint8 cache: {est_gb:.2f} GB)")

    stem_to_idx = {p.stem: i for i, p in enumerate(all_paths)}

    if tmp_dat_path.exists():
        tmp_dat_path.unlink()
    mm = np.memmap(tmp_dat_path, dtype=np.uint8, mode="w+", shape=(n_imgs, 3, 224, 224))

    chunks = []
    for start in range(0, n_imgs, chunk_size):
        end = min(start + chunk_size, n_imgs)
        chunks.append((start, [str(p) for p in all_paths[start:end]]))

    print(f"[INFO] Building cache with {num_workers} workers ({len(chunks)} chunks)")
    done_count = 0
    last_print = time.time()
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for start_idx, arr_chunk in executor.map(_process_chunk, chunks):
            mm[start_idx : start_idx + len(arr_chunk)] = arr_chunk
            done_count += len(arr_chunk)
            if time.time() - last_print >= 5.0 or done_count == n_imgs:
                pct = done_count / n_imgs * 100
                elapsed = time.time() - t0
                rate = done_count / max(elapsed, 1e-6)
                eta = (n_imgs - done_count) / max(rate, 1e-6)
                print(f"[INFO] Progress: {done_count:5d}/{n_imgs} ({pct:5.1f}%) | {rate:.0f} img/s | ETA {eta:.0f}s")
                last_print = time.time()

    mm.flush()
    del mm

    if dat_path.exists():
        dat_path.unlink()
    tmp_dat_path.rename(dat_path)

    meta = {
        "count": n_imgs,
        "shape": [n_imgs, 3, 224, 224],
        "dtype": "uint8",
        "stem_to_idx": stem_to_idx,
    }
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(meta, f)

    total_time = time.time() - t0
    print(f"[INFO] Cache ready in {total_time:.1f}s -> {dat_path} ({dat_path.stat().st_size / (1024**3):.2f} GB), index={index_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Đóng gói memmap cache uint8 cho ảnh PPI")
    parser.add_argument("--src", type=str, default=str(PPI_BASE_DIR), help="Thư mục ảnh PPI đầu vào")
    parser.add_argument("--dst", type=str, default=str(CACHE_DIR), help="Thư mục lưu file cache memmap")
    parser.add_argument("--dat_name", type=str, default="ppi_uint8_cache.dat", help="Tên file .dat")
    parser.add_argument("--workers", type=int, default=8, help="Số tiến trình CPU")
    parser.add_argument("--chunk_size", type=int, default=256, help="Số ảnh mỗi lô")
    args = parser.parse_args()

    src_p = Path(args.src) if Path(args.src).is_absolute() else PROJECT_ROOT / args.src
    dst_p = Path(args.dst) if Path(args.dst).is_absolute() else PROJECT_ROOT / args.dst
    build_cache(src_dir=src_p, dst_dir=dst_p, dat_name=args.dat_name, num_workers=args.workers, chunk_size=args.chunk_size)

