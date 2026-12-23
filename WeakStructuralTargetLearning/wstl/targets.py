import torch
import torch.nn.functional as F

@torch.no_grad()
def make_region_ratio_target(mask: torch.Tensor, out_size) -> torch.Tensor:
    """
    return:
        ratio_target: (B,1,D5,H5,W5), each value is foreground occupancy ratio
    """
    if mask.dim() == 4:
        mask = mask.unsqueeze(1)
    elif mask.dim() == 5:
        if mask.shape[1] != 1:
            mask = mask.argmax(dim=1, keepdim=True)
    else:
        raise ValueError(f"Unsupported mask shape: {tuple(mask.shape)}")

    mask = (mask > 0).float()
    ratio_target = F.adaptive_avg_pool3d(mask, output_size=out_size)
    ratio_target = ratio_target.clamp(0.0, 1.0)
    ratio_target = torch.nan_to_num(ratio_target, nan=0.0, posinf=1.0, neginf=0.0)
    return ratio_target

    
@torch.no_grad()
def make_block_geometry_target(mask: torch.Tensor, out_size, eps: float = 1e-4):
    """
    return:
        target: (B,D5,H5,W5), long

    classes:
        0: empty
        1: volumetric / blob
        2: line / tubular
        3: plane / sheet
    """
    if mask.dim() == 4:
        mask = mask.unsqueeze(1)
    elif mask.dim() == 5:
        if mask.shape[1] != 1:
            mask = mask.argmax(dim=1, keepdim=True)
    else:
        raise ValueError(f"Unsupported mask shape: {tuple(mask.shape)}")

    mask = (mask > 0).float()
    B, _, D, H, W = mask.shape
    d5, h5, w5 = out_size
    device = mask.device
    dtype = mask.dtype

    z = torch.linspace(-1, 1, D, device=device, dtype=dtype).view(1, 1, D, 1, 1)
    y = torch.linspace(-1, 1, H, device=device, dtype=dtype).view(1, 1, 1, H, 1)
    x = torch.linspace(-1, 1, W, device=device, dtype=dtype).view(1, 1, 1, 1, W)

    occ = F.adaptive_avg_pool3d(mask, out_size).squeeze(1)
    cnt = F.adaptive_avg_pool3d(mask, out_size).clamp_min(eps)

    mz = F.adaptive_avg_pool3d(mask * z, out_size) / cnt
    my = F.adaptive_avg_pool3d(mask * y, out_size) / cnt
    mx = F.adaptive_avg_pool3d(mask * x, out_size) / cnt

    mzz = F.adaptive_avg_pool3d(mask * z * z, out_size) / cnt
    myy = F.adaptive_avg_pool3d(mask * y * y, out_size) / cnt
    mxx = F.adaptive_avg_pool3d(mask * x * x, out_size) / cnt

    mzy = F.adaptive_avg_pool3d(mask * z * y, out_size) / cnt
    mzx = F.adaptive_avg_pool3d(mask * z * x, out_size) / cnt
    myx = F.adaptive_avg_pool3d(mask * y * x, out_size) / cnt

    czz = mzz - mz * mz
    cyy = myy - my * my
    cxx = mxx - mx * mx
    czy = mzy - mz * my
    czx = mzx - mz * mx
    cyx = myx - my * mx

    cov = torch.stack([
        torch.stack([czz, czy, czx], dim=-1),
        torch.stack([czy, cyy, cyx], dim=-1),
        torch.stack([czx, cyx, cxx], dim=-1),
    ], dim=-2)

    cov = cov.squeeze(1)  # (B,D5,H5,W5,3,3)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(eps)
    eigvals = torch.sort(eigvals, dim=-1, descending=True).values

    l1 = eigvals[..., 0]
    l2 = eigvals[..., 1]
    l3 = eigvals[..., 2]

    linearity = (l1 - l2) / l1.clamp_min(eps)
    planarity = (l2 - l3) / l1.clamp_min(eps)
    volumetricity = l3 / l1.clamp_min(eps)

    scores = torch.stack([volumetricity, linearity, planarity], dim=1)
    target = scores.argmax(dim=1) + 1
    target = target.long()

    empty = occ <= eps
    target[empty] = 0

    return target


def rule_loss_fn(region_ratio_pred, region_shape_logits, GT):

    region_target = make_region_ratio_target(GT, out_size=region_ratio_pred.shape[2:])
    shape_target = make_block_geometry_target(GT, out_size=region_shape_logits.shape[2:])

    loss_shape = F.cross_entropy(region_shape_logits, shape_target)
    loss_region = F.smooth_l1_loss(torch.sigmoid(region_ratio_pred), region_target)
  
    loss_rule = loss_region + loss_shape
    return loss_rule