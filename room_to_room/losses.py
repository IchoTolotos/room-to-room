"""Photometric, geometry and optional masked completion objectives."""

import torch
import torch.nn.functional as F


def patch_ssim(image, target, *, window=7, stride=2):
    """Mean channel-wise SSIM on valid box windows, NHWC inputs in [0, 1]."""
    x = image.permute(0, 3, 1, 2)
    y = target.permute(0, 3, 1, 2)
    moments = torch.cat((x, y, x * x, y * y, x * y), dim=1)
    a, b, xx, yy, xy = F.avg_pool2d(moments, window, stride=stride).chunk(5, dim=1)
    luminance = (2 * a * b + 0.01**2) / (a * a + b * b + 0.01**2)
    contrast = (2 * (xy - a * b) + 0.03**2) / (xx - a * a + yy - b * b + 0.03**2)
    return (luminance * contrast).mean()


def rgb_loss(predicted, target):
    return 0.8 * (predicted - target).abs().mean() + 0.2 * (1 - patch_ssim(predicted, target))


def completion_loss(predicted, target, mask):
    """Exclude real pixels from both L1 and the gradient through overlapping SSIM windows."""
    fixed = predicted.detach()
    prediction = torch.where(mask > 0, predicted, fixed)
    return rgb_loss(prediction, mask * target + (1 - mask) * fixed)


def geometry_loss(expected_depth, alpha, target):
    """Penalize relative depth disagreement and excess opacity in measured free space."""
    known = (target > 0) & (alpha > 0.5) & (expected_depth > 1e-3)
    ratio = expected_depth.clamp_min(1e-3) / target.clamp_min(1e-3)
    error = ratio.log().abs() + 2 * torch.relu(0.9 - ratio)
    return torch.where(known, error, 0).sum() / known.sum().clamp_min(1)
