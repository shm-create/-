"""Masked loss functions for forecasting."""

import torch
import torch.nn.functional as F

from config import HUBER_DELTA, LOSS_MAE_WEIGHT


def _align_mask(pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.unsqueeze(-1) if mask.dim() == 2 else mask
    if mask.shape[:2] != pred.shape[:2]:
        mask = mask.view(pred.shape[0], pred.shape[1], 1)
    return mask


def masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"pred shape {pred.shape} != target shape {target.shape}")

    mask = _align_mask(pred, mask)
    safe_target = torch.where(mask > 0, target, torch.zeros_like(target))
    diff_sq = (pred - safe_target) ** 2
    weighted = diff_sq * mask
    denom = mask.sum().clamp(min=1.0)
    return weighted.sum() / denom


def masked_mae(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    mask = _align_mask(pred, mask)
    safe_target = torch.where(mask > 0, target, torch.zeros_like(target))
    diff = (pred - safe_target).abs()
    weighted = diff * mask
    denom = mask.sum().clamp(min=1.0)
    return weighted.sum() / denom


def masked_huber(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    delta: float = HUBER_DELTA,
) -> torch.Tensor:
    mask = _align_mask(pred, mask)
    safe_target = torch.where(mask > 0, target, torch.zeros_like(target))
    loss = F.huber_loss(pred, safe_target, reduction="none", delta=delta)
    weighted = loss * mask
    denom = mask.sum().clamp(min=1.0)
    return weighted.sum() / denom


def masked_forecast_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    mae_weight: float = LOSS_MAE_WEIGHT,
    delta: float = HUBER_DELTA,
) -> torch.Tensor:
    """Huber + light MAE to reduce over-smoothing from pure MSE."""
    huber = masked_huber(pred, target, mask, delta=delta)
    mae = masked_mae(pred, target, mask)
    return (1.0 - mae_weight) * huber + mae_weight * mae


def masked_difference_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """MAE on day-to-day changes, using only adjacent valid target pairs."""
    if pred.size(1) < 2:
        return pred.new_tensor(0.0)
    pred_diff = pred[:, 1:] - pred[:, :-1]
    target_diff = target[:, 1:] - target[:, :-1]
    pair_mask = _align_mask(pred[:, 1:], mask[:, 1:] * mask[:, :-1])
    return masked_mae(pred_diff, target_diff, pair_mask)


def masked_residual_forecast_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    baseline: torch.Tensor,
    residual_weight: float = 0.25,
    diff_weight: float = 0.10,
) -> torch.Tensor:
    """Forecast loss plus light residual and high-frequency difference terms."""
    main = masked_forecast_loss(pred, target, mask)
    residual = masked_forecast_loss(pred - baseline, target - baseline, mask)
    diff = masked_difference_loss(pred, target, mask)
    return main + residual_weight * residual + diff_weight * diff
