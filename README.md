# Phân loại Trạng thái Mưa và Cảnh báo Hạn Cực Ngắn từ Ảnh Radar Thời tiết Nhà Bè (Nha Be Radar Precipitation Nowcasting)

Mã nguồn thực nghiệm cho **Đồ án cơ sở trong Khoa học dữ liệu (AS3183 — HK261)**, Khoa Khoa học Ứng dụng, Trường Đại học Bách khoa – ĐHQG TP.HCM.

- **Sinh viên thực hiện:** Nguyễn Quang Tùng (MSSV: `2413876`, Lớp `L01`)
- **Giảng viên hướng dẫn:** ThS. Lê Đình Quyết, ThS. Nguyễn Văn Gia Thịnh, GS. TS. Phan Thành An

---

## 1. Tổng quan bài toán & Phương pháp

Đề tài tiếp cận bài toán dự báo mưa hạn cực ngắn (*Precipitation Nowcasting*, mốc $0\text{h}, +1\text{h}, +2\text{h}, +3\text{h}$) theo hướng **phân loại 5 cấp độ trạng thái thời tiết** (*Clear, Light rain, Moderate rain, Heavy rain, Very heavy rain*) từ chuỗi $T = 4$ ảnh phản xạ bề mặt PPI liên tiếp theo chu kỳ quét thực tế $3'$--$7'$--$3'$ phút tại Trạm Radar thời tiết Nhà Bè (bán kính hiệu dụng 150 km).

Các thành phần kỹ thuật cốt lõi trong `src_v3/`:
- **Tiền xử lý quy mô lớn (24 tháng, 2024–2025, 207.772 lần quét RAW SIGMET):** Phân tách chế độ *Long/Short Range*, gán nhãn theo công thức trọng số mũ $X_{\mathrm{label}}$ (chuẩn hóa Log-Sum-Exp), lọc trung vị $5 \times 5$, tăng cường tương phản và đóng gói bộ đệm nhị phân `uint8` memory-mapped (`ppi_uint8_cache.dat`).
- **Kiến trúc `ConvNeXt-B` 12 kênh:** Tùy biến lớp *Stem* đầu vào $X \in \mathbb{R}^{12 \times 224 \times 224}$ (ghép 4 ảnh PPI RGB) bảo toàn năng lượng tín hiệu, kết hợp tăng cường biến đổi đối xứng đồng bộ (*Synchronized Geometric Symmetry*), hàm mất mát *Focal Loss* ($\gamma = 2.0$) và tiêu chí dừng sớm điều hòa (*Harmonic Early Stopping* giữa Accuracy và Macro F1).
- **Học chuyển giao 2 giai đoạn (2-Stage Transfer Learning):** Khởi tạo từ `ImageNet-22k` $\rightarrow$ tiền huấn luyện miền trên **27.777 chuỗi radar nhiệt đới/ven biển từ 6 trạm NOAA NEXRAD** $\rightarrow$ tinh chỉnh tốc độ học phân tầng (*Differential Learning Rates*) trên dữ liệu Trạm Nhà Bè.
- **Kiểm định thống kê & Hiệu chuẩn xác suất:** Đối chứng 1-1 *Stratified 10-Fold Cross-Validation*, kiểm định tách khối thời gian nghiêm ngặt *Train 2024 / Test 2025*, kiểm định *Paired Bootstrap* ($B = 10.000$), hiệu chuẩn xác suất *Nested OOF Temperature Scaling* và phân tích tầm quan trọng chuỗi thời gian *Temporal Permutation Feature Importance*.

---

## 2. Tóm tắt kết quả chính (24 tháng, 2024–2025)

### Stratified 10-Fold Cross-Validation (NOAA NEXRAD Transfer)
| Mốc thời gian | OOF Accuracy | ECE sau Temperature Scaling |
| :---: | :---: | :---: |
| **$0\text{h}$** (Nhận dạng tức thời) | **86.44%** | 1.97% – 2.73% (trên các mốc) |
| **$+1\text{h}$** | **80.18%** | — |
| **$+2\text{h}$** | **76.85%** | — |
| **$+3\text{h}$** | **74.69%** | — |

- Vượt đường cơ sở *Persistence Baseline* ($+4.87\%$ đến $+17.67\%$ về Accuracy; $+13.07\%$ đến $+35.22\%$ về *Heavy+ CSI*).
- Vượt nhánh khởi tạo *ImageNet-22k* trên **38/40** cặp fold đối chứng (có ý nghĩa thống kê ở cấp độ fold tại $0\text{h}, +2\text{h}, +3\text{h}$ với $p_t \le 0.0041$).

### Kiểm định tách khối thời gian nghiêm ngặt (`Train 2024 / Test 2025`, mốc $+2\text{h}$)
- Tổ hợp 10 folds đạt **66.31%** Accuracy, **48.36%** *Heavy+ CSI* (vượt *Persistence* 39.07% thêm $+9.29\%$), đồng thời giảm tỷ lệ báo động giả *FAR* từ 43.87% xuống **30.83%**.

---

## 3. Cấu trúc kho mã nguồn

| Đường dẫn | Vai trò |
| :--- | :--- |
| `src_v3/preprocess_pipeline.py` | Giải mã tệp RAW SIGMET, tính $X_{\mathrm{label}}$, gom chuỗi $3'$--$7'$--$3'$ phút, ánh xạ 4 mốc $\{0\text{h}, +1\text{h}, +2\text{h}, +3\text{h}\}$ và xuất ảnh PPI $224 \times 224$. |
| `src_v3/build_ppi_cache.py` | Áp dụng lọc trung vị $5 \times 5$ + `autocontrast` và đóng gói bộ đệm `uint8` memory-mapped (`ppi_uint8_cache.dat`). |
| `src_v3/radar_dataset_v3.py` | `Dataset` PyTorch đọc memmap/ảnh, đồng bộ phép tăng cường hình học trên 4 khung hình (`SynchronizedSequenceTransform`) và chia Stratified K-Fold. |
| `src_v3/model_v3.py` | Tùy biến kiến trúc `ConvNeXt-B` 12 kênh, hỗ trợ nạp trọng số `in22k` / `nexrad_transfer` và tối ưu phân tầng *Differential LR*. |
| `src_v3/losses.py` | Cài đặt `FocalLoss` ($\gamma = 2.0$) và trọng số lớp làm mượt *Square-root Inverse Frequency*. |
| `src_v3/early_stopping.py` | Cơ chế dừng sớm `CompositeEarlyStopping` (hỗ trợ `harmonic`, `both_peak`, `acc`, `f1`, `loss`). |
| `src_v3/nexrad_downloader.py` | Tải đa luồng dữ liệu NOAA NEXRAD Level II từ AWS Open Data và kết xuất PPI/nhãn đồng nhất với Nhà Bè. |
| `src_v3/pretrain_nexrad.py` | Huấn luyện Giai đoạn 1 trên tập radar nhiệt đới/ven biển NOAA NEXRAD. |
| `src_v3/train_transfer_kfold.py` | Huấn luyện Giai đoạn 2 theo *Stratified 10-Fold CV* trên dữ liệu Nhà Bè cho 4 mốc thời gian. |
| `src_v3/train_temporal_split.py` | Huấn luyện và đánh giá mù theo tách khối thời gian *Train 2024 / Test 2025*. |
| `src_v3/evaluate_v3.py` | Tổng hợp dự đoán Out-of-Fold (OOF), tính Accuracy / Macro F1 / Harmonic Score và xuất ma trận nhầm lẫn. |
| `src_v3/statistical_analysis.py` | Chạy *Paired Bootstrap* ($B = 10.000$), *Nested OOF Temperature Scaling* và *Temporal Permutation Feature Importance*. |
| `Colab_Pro_L4_Train_ImageNet22k.ipynb` | Notebook thực thi huấn luyện đối chứng trên Google Colab Pro (GPU NVIDIA L4 24 GB). |
| `requirements.txt` | Danh sách thư viện Python cốt lõi (`arm_pyart`, `torch`, `timm`, `scikit-learn`, `scipy`, ...). |

---

## 4. Hướng dẫn cài đặt và tái lập thực nghiệm

### Cài đặt môi trường
```bash
pip install -r requirements.txt
# Tùy chọn nếu tải dữ liệu NOAA NEXRAD Level II từ AWS Open Data:
pip install nexradaws
```

### Quy trình chạy thực nghiệm chuẩn (`src_v3`)
```bash
# 1. Tiền xử lý tệp RAW SIGMET và xuất ảnh PPI 224x224
python src_v3/preprocess_pipeline.py --raw_dirs E:/2024 E:/2025 --workers 8

# 2. Đóng gói Memmap Cache (uint8) tăng tốc đọc dữ liệu
python src_v3/build_ppi_cache.py --workers 8

# 3. (Giai đoạn 1) Tải NOAA NEXRAD và tiền huấn luyện miền radar (mốc +2h)
python src_v3/nexrad_downloader.py --preset tropical_xlarge --target_hours 2
python src_v3/pretrain_nexrad.py --horizon 2h --epochs 25 --patience 6 --batch_size 12 --accum_steps 3

# 4. (Giai đoạn 2) Huấn luyện Stratified 10-Fold CV trên Trạm Nhà Bè (NEXRAD Transfer & ImageNet-22k)
python src_v3/train_transfer_kfold.py --horizon 2h --run_all --pretrained_mode nexrad_transfer --early_stop_metric harmonic --loss_type focal
python src_v3/train_transfer_kfold.py --horizon 2h --run_all --pretrained_mode in22k --early_stop_metric harmonic --loss_type focal

# 5. Kiểm định tách khối thời gian Train 2024 / Test 2025 (mốc +2h)
python src_v3/train_temporal_split.py --horizon 2h --run_all --pretrained_mode nexrad_transfer

# 6. Tổng hợp OOF, kiểm định thống kê & hiệu chuẩn xác suất
python src_v3/evaluate_v3.py --ckpt_dir outputs/checkpoints_v3_24m --num_folds 10
python src_v3/statistical_analysis.py --B 10000 --B_auc 5000
```

> **Lưu ý về dữ liệu:** Dữ liệu quét radar thô (RAW SIGMET) của Trạm Radar thời tiết Nhà Bè thuộc quyền quản lý của **Đài Khí tượng Thủy văn khu vực Nam Bộ** và không được phân phối công khai trong kho mã nguồn này. Dữ liệu radar đối chứng/tiền huấn luyện NOAA NEXRAD Level II là dữ liệu mở trên AWS Open Data và có thể tải trực tiếp thông qua `src_v3/nexrad_downloader.py`.
