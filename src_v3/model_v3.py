"""
================================================================================
SRC_V3: KIẾN TRÚC MẠNG HỌC SÂU CONVNEXT-B VỚI HỌC CHUYỂN GIAO & TỐI ƯU PHÂN TẦNG
================================================================================
Mục đích:
- Tùy biến ConvNeXt-B (88.6M params) cho bài toán Nowcasting từ 4 ảnh PPI (12 kênh).
- Hỗ trợ 2 chế độ nạp trọng số tiền huấn luyện (Transfer Learning):
  1. 'in22k': Nạp trực tiếp trọng số ImageNet-22k từ Meta AI qua timm.
  2. 'nexrad_transfer': Nạp trọng số đã được tiền huấn luyện trên dữ liệu radar NOAA NEXRAD.
- Cung cấp cơ chế Differential Learning Rate (Tốc độ học phân tầng):
  * Backbone (bộ trích xuất đặc trưng): Tốc độ học thấp (ví dụ: base_lr * 0.1) để giữ lại
    các đặc trưng khí tượng đã học.
  * Classifier Head: Tốc độ học cao hơn (base_lr) để thích ứng nhanh với nhãn trạm Nhà Bè.
================================================================================
"""
from pathlib import Path
import sys
import torch
import torch.nn as nn
import timm

# Thiết lập UTF-8 tránh lỗi console Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def build_convnext_v3(
    num_classes: int = 5,
    in_channels: int = 12,
    head_init_scale: float = 0.001,
    drop_path_rate: float = 0.2,
    pretrained_mode: str = "in22k",
    checkpoint_path: str | Path | None = None
) -> nn.Module:
    """
    Xây dựng mô hình ConvNeXt-B cho bài toán Nowcasting V3.
    
    Tham số:
        num_classes: Số lượng lớp đầu ra (5 cấp độ thời tiết).
        in_channels: Số kênh ảnh đầu vào (12 kênh = 4 ảnh x 3 kênh RGB).
        head_init_scale: Hệ số suy giảm trọng số lớp Head ban đầu.
        drop_path_rate: Tỷ lệ Stochastic Depth chống overfitting.
        pretrained_mode: 'in22k', 'nexrad_transfer', hoặc 'scratch'.
        checkpoint_path: Đường dẫn file trọng số tiền huấn luyện NEXRAD (nếu có).
    """
    is_timm_pretrained = (pretrained_mode == "in22k")
    
    print("=" * 75)
    print("KHỞI TẠO KIẾN TRÚC CONVNEXT-B NOWCASTING V3")
    print(f"-> Chế độ Pretrained   : {pretrained_mode.upper()}")
    print(f"-> Số kênh đầu vào     : {in_channels} (4 ảnh PPI RGB liên tiếp)")
    print(f"-> Stochastic Depth    : {drop_path_rate}")
    print(f"-> Head init scale     : {head_init_scale}")

    # 1. Tạo mô hình ConvNeXt-B cơ sở từ timm
    model = timm.create_model(
        'convnext_base.fb_in22k',
        pretrained=is_timm_pretrained,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate
    )

    # 2. Thích ứng lớp Stem 12 kênh bảo toàn năng lượng tín hiệu
    orig_stem = model.stem[0]
    new_stem = nn.Conv2d(
        in_channels=in_channels,
        out_channels=orig_stem.out_channels,
        kernel_size=orig_stem.kernel_size,
        stride=orig_stem.stride,
        padding=orig_stem.padding,
        bias=(orig_stem.bias is not None)
    )

    with torch.no_grad():
        orig_weight = orig_stem.weight.data  # shape: (128, 3, 4, 4)
        repeat_factor = in_channels // 3
        # Lặp lại trọng số 3 kênh gốc 4 lần và chia đều cho 4 để giữ nguyên biên độ phương sai hoạt hóa
        new_weight = orig_weight.repeat(1, repeat_factor, 1, 1) / repeat_factor
        new_stem.weight.copy_(new_weight)
        if orig_stem.bias is not None:
            new_stem.bias.copy_(orig_stem.bias.data)

    model.stem[0] = new_stem

    # 3. Scale trọng số lớp phân loại Head
    if hasattr(model.head, "fc") and isinstance(model.head.fc, nn.Linear):
        model.head.fc.weight.data.mul_(head_init_scale)
        model.head.fc.bias.data.mul_(head_init_scale)

    # 4. Nếu nạp trọng số chuyển giao từ NEXRAD
    if pretrained_mode == "nexrad_transfer" and checkpoint_path is not None:
        ckpt_path = Path(checkpoint_path)
        if ckpt_path.exists():
            print(f"-> Nạp trọng số chuyển giao từ NEXRAD: {ckpt_path.name}")
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            # Nếu số lớp phân loại khác nhau, bỏ qua trọng số lớp head
            if "head.fc.weight" in state_dict and state_dict["head.fc.weight"].shape[0] != num_classes:
                print("   (Bỏ qua lớp Head để khởi tạo lại cho 5 lớp trạm Nhà Bè)")
                del state_dict["head.fc.weight"]
                del state_dict["head.fc.bias"]
            model.load_state_dict(state_dict, strict=False)
        else:
            print(f"[Cảnh báo] Không tìm thấy file checkpoint: {ckpt_path}. Dùng trọng số mặc định.")

    print("=" * 75)
    return model


def get_differential_optimizer(
    model: nn.Module,
    base_lr: float = 5e-5,
    backbone_lr_factor: float = 0.2,
    weight_decay: float = 1e-2
) -> torch.optim.Optimizer:
    """
    Tạo bộ tối ưu AdamW với tốc độ học phân tầng (Differential Learning Rates):
    - Backbone nhận tốc độ học = base_lr * backbone_lr_factor
    - Classifier Head nhận tốc độ học đầy đủ = base_lr
    """
    head_params = []
    backbone_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "head" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    param_groups = [
        {"params": backbone_params, "lr": base_lr * backbone_lr_factor, "weight_decay": weight_decay},
        {"params": head_params, "lr": base_lr, "weight_decay": weight_decay}
    ]

    optimizer = torch.optim.AdamW(param_groups)
    return optimizer

