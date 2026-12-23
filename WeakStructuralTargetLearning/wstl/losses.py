import torch

def dice_mask_loss(score, target, mask):
    target = target.float()
    mask = mask.float()
    smooth = 1e-5
    intersect = torch.sum(score * target * mask)
    y_sum = torch.sum(target * target * mask)
    z_sum = torch.sum(score * score * mask)
    loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
    loss = 1 - loss
    return loss

def dice_loss(score, target):
    target = target.float()
    smooth = 1e-5
    intersect = torch.sum(score * target)
    y_sum = torch.sum(target * target)
    z_sum = torch.sum(score * score)
    loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
    loss = 1 - loss
    return loss
