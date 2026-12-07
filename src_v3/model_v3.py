"""12-channel ConvNeXt-B builder with transfer-learning initialization and differential LR."""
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
    """Build 12-channel ConvNeXt-B with optional NEXRAD checkpoint initialization."""
    is_timm_pretrained = (pretrained_mode == "in22k")
    print(f"[INFO] ConvNeXt-B | mode={pretrained_mode} | in_ch={in_channels} | drop_path={drop_path_rate} | head_scale={head_init_scale}")

    model = timm.create_model(
        'convnext_base.fb_in22k',
        pretrained=is_timm_pretrained,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate
    )

    # Adapt 3-channel stem to N channels while preserving activation variance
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
        orig_weight = orig_stem.weight.data  # (128, 3, 4, 4)
        repeat_factor = in_channels // 3
        new_weight = orig_weight.repeat(1, repeat_factor, 1, 1) / repeat_factor
        new_stem.weight.copy_(new_weight)
        if orig_stem.bias is not None:
            new_stem.bias.copy_(orig_stem.bias.data)

    model.stem[0] = new_stem

    if hasattr(model.head, "fc") and isinstance(model.head.fc, nn.Linear):
        model.head.fc.weight.data.mul_(head_init_scale)
        model.head.fc.bias.data.mul_(head_init_scale)

    if pretrained_mode == "nexrad_transfer" and checkpoint_path is not None:
        ckpt_path = Path(checkpoint_path)
        if ckpt_path.exists():
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if "head.fc.weight" in state_dict and state_dict["head.fc.weight"].shape[0] != num_classes:
                del state_dict["head.fc.weight"]
                del state_dict["head.fc.bias"]
                print(f"[INFO] Loaded NEXRAD checkpoint (re-initialized head): {ckpt_path.name}")
            else:
                print(f"[INFO] Loaded NEXRAD checkpoint: {ckpt_path.name}")
            model.load_state_dict(state_dict, strict=False)
        else:
            print(f"[WARN] Checkpoint not found: {ckpt_path}. Using default initialization.")

    return model


def get_differential_optimizer(
    model: nn.Module,
    base_lr: float = 5e-5,
    backbone_lr_factor: float = 0.2,
    weight_decay: float = 1e-2
) -> torch.optim.Optimizer:
    """Create AdamW optimizer with backbone_lr = base_lr * backbone_lr_factor and head_lr = base_lr."""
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

