"""Training script for short-term (90d) and long-term (365d) forecasting."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE,
    COV_COLS,
    EPOCHS,
    FEATURE_COLS,
    GRAD_CLIP,
    H_LONG,
    H_SHORT,
    LEARNING_RATE,
    LOOKBACK,
    MODEL_ATTN_DIM,
    MODEL_BIDIRECTIONAL,
    MODEL_DROPOUT,
    MODEL_HIDDEN,
    MODEL_LAYERS,
    MODEL_TYPES,
    PATIENCE,
    SCHEDULER_FACTOR,
    SCHEDULER_PATIENCE,
    SEED,
    TF_D_MODEL,
    TF_DEC_LAYERS,
    TF_DROPOUT,
    TF_ENC_LAYERS,
    TF_FFN,
    TF_LONG,
    TF_LOSS_LONG,
    TF_LOSS_SHORT,
    TF_LR,
    TF_NHEAD,
    TF_SHORT,
    TF_STEP_DIM,
    TORCH_NUM_THREADS,
    WEIGHT_DECAY,
    MSTFN_D_MODEL,
    MSTFN_DROPOUT,
    MSTFN_FFN,
    MSTFN_LONG,
    MSTFN_LOSS_LONG,
    MSTFN_LOSS_SHORT,
    MSTFN_LR,
    MSTFN_NHEAD,
    MSTFN_POWER_LAYERS,
    MSTFN_RES_HIDDEN,
    MSTFN_SHORT,
    MSTFN_TREND_LAYERS,
    CALENDAR_COLS,
    POWER_COLS,
    WEATHER_COLS,
    model_checkpoint_dir,
)
from dataset import build_datasets, verify_no_test_overlap
from loss import masked_residual_forecast_loss
from model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    torch.set_num_threads(TORCH_NUM_THREADS)
    return torch.device("cpu")


def learning_rate_for(model_type: str, task: str = "short") -> float:
    if model_type == "transformer":
        return (TF_SHORT if task == "short" else TF_LONG).get("lr", TF_LR)
    if model_type == "mstfn":
        return MSTFN_LR
    return LEARNING_RATE


def model_kwargs(model_type: str, horizon: int, task: str = "short") -> dict:
    common = {
        "n_features": len(FEATURE_COLS),
        "n_cov": len(COV_COLS),
        "horizon": horizon,
    }
    if model_type == "lstm":
        return {
            **common,
            "hidden_size": MODEL_HIDDEN,
            "num_layers": MODEL_LAYERS,
            "dropout": MODEL_DROPOUT,
            "bidirectional": MODEL_BIDIRECTIONAL,
            "attn_dim": MODEL_ATTN_DIM,
        }
    if model_type == "mstfn":
        task_cfg = MSTFN_SHORT if task == "short" else MSTFN_LONG
        return {
            **common,
            "n_power": len(POWER_COLS),
            "n_calendar": len(CALENDAR_COLS),
            "n_weather": len(WEATHER_COLS),
            "d_model": MSTFN_D_MODEL,
            "nhead": MSTFN_NHEAD,
            "power_layers": MSTFN_POWER_LAYERS,
            "trend_layers": task_cfg.get("trend_layers", MSTFN_TREND_LAYERS),
            "dim_feedforward": MSTFN_FFN,
            "res_hidden": task_cfg["res_hidden"],
            "dropout": task_cfg["dropout"],
            "trend_alpha": task_cfg["trend_alpha"],
            "residual_beta": task_cfg["residual_beta"],
            "amp_ratio": task_cfg["amp_ratio"],
            "weather_scale": task_cfg["weather_scale"],
            "clamp_mode": task_cfg.get("clamp_mode", "full"),
            "zero_init_residual": task_cfg.get("zero_init_residual", True),
            "res_kernel": task_cfg.get("res_kernel", 3),
            "res_direct_scale": task_cfg.get("res_direct_scale", 0.0),
            "calendar_pool": task_cfg.get("calendar_pool", "mean"),
            "use_recent_level": task_cfg.get("use_recent_level", False),
        }
    if model_type == "transformer":
        task_cfg = TF_SHORT if task == "short" else TF_LONG
        return {
            **common,
            "n_calendar": len(CALENDAR_COLS),
            "n_weather": len(WEATHER_COLS),
            "d_model": TF_D_MODEL,
            "nhead": TF_NHEAD,
            "num_encoder_layers": TF_ENC_LAYERS,
            "num_decoder_layers": TF_DEC_LAYERS,
            "dim_feedforward": TF_FFN,
            "dropout": task_cfg["dropout"],
            "step_dim": TF_STEP_DIM,
            "residual_scale": task_cfg["residual_scale"],
            "amp_ratio": task_cfg["amp_ratio"],
            "local_kernel": task_cfg["local_kernel"],
            "local_scale": task_cfg.get("local_scale", 1.0),
            "weather_scale": task_cfg.get("weather_scale", 1.0),
            "clamp_mode": task_cfg.get("clamp_mode", "full"),
        }
    return {
        **common,
        "d_model": TF_D_MODEL,
        "nhead": TF_NHEAD,
        "num_encoder_layers": TF_ENC_LAYERS,
        "num_decoder_layers": TF_DEC_LAYERS,
        "dim_feedforward": TF_FFN,
        "dropout": TF_DROPOUT,
        "step_dim": TF_STEP_DIM,
    }


def loss_weights_for(model_type: str, task: str) -> dict[str, float]:
    if model_type == "transformer":
        return TF_LOSS_SHORT if task == "short" else TF_LOSS_LONG
    if model_type == "mstfn":
        return MSTFN_LOSS_SHORT if task == "short" else MSTFN_LOSS_LONG
    return {"residual_weight": 0.25, "diff_weight": 0.10}


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    residual_weight: float = 0.25,
    diff_weight: float = 0.10,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        mask = batch["y_mask"].to(device)
        y_cov = batch["y_cov"].to(device)
        y_base = batch["y_base"].to(device)

        if is_train:
            optimizer.zero_grad()

        pred = model(x, y_cov, y_base)
        loss = masked_residual_forecast_loss(
            pred,
            y,
            mask,
            y_base,
            residual_weight=residual_weight,
            diff_weight=diff_weight,
        )

        if is_train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def train(
    task: str,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
    ckpt_dir: Path | None = None,
    model_type: str = "lstm",
) -> Path:
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unknown model_type={model_type}; expected one of {MODEL_TYPES}")

    set_seed(seed)
    device = resolve_device()
    horizon = H_SHORT if task == "short" else H_LONG
    out_dir = Path(ckpt_dir) if ckpt_dir is not None else model_checkpoint_dir(model_type)
    lr = learning_rate_for(model_type, task)

    print(f"Device: {device} (cuda_available={torch.cuda.is_available()})")
    print(f"Model: {model_type}")
    print(f"Seed: {seed}")
    if device.type == "cpu":
        print(
            "NOTE: No usable GPU on this machine (/dev/nvidia* missing / driver too old). "
            f"Training on CPU with {TORCH_NUM_THREADS} threads; model sized for CPU."
        )

    train_ds, val_ds, test_ds, stats, meta = build_datasets(task)
    print(f"Task: {task}, horizon={horizon}, device={device}")
    print(f"  test block:    last {meta['test_block_days']} days (start index {meta['test_start']})")
    print(f"  train samples: {meta['train_count']}")
    print(f"  val samples:   {meta['val_count']}")
    print(f"  test anchor:   {meta['test_anchor']} (index)")
    print(f"  n_features={len(FEATURE_COLS)}, n_cov={len(COV_COLS)}")

    train_anchors = train_ds.anchors + val_ds.anchors
    assert verify_no_test_overlap(train_anchors, horizon, meta["test_start"])

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=g,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    cfg = model_kwargs(model_type, horizon, task=task)
    lw = loss_weights_for(model_type, task)
    model = build_model(model_type, **cfg).to(device)
    print(
        f"  loss_weights: residual={lw['residual_weight']:.2f}, "
        f"diff={lw['diff_weight']:.2f}"
    )
    if model_type == "mstfn":
        print(
            f"  mstfn_scales: trend_alpha={cfg['trend_alpha']}, "
            f"residual_beta={cfg['residual_beta']}, amp_ratio={cfg['amp_ratio']}, "
            f"weather_scale={cfg['weather_scale']}, clamp_mode={cfg['clamp_mode']}, "
            f"zero_init_residual={cfg['zero_init_residual']}, "
            f"res_kernel={cfg['res_kernel']}, res_direct_scale={cfg['res_direct_scale']}, "
            f"calendar_pool={cfg['calendar_pool']}, use_recent_level={cfg['use_recent_level']}"
        )
    if model_type == "transformer":
        print(
            f"  transformer_scales: residual_scale={cfg['residual_scale']}, "
            f"amp_ratio={cfg['amp_ratio']}, dropout={cfg['dropout']}, "
            f"local_kernel={cfg['local_kernel']}, local_scale={cfg['local_scale']}, "
            f"weather_scale={cfg['weather_scale']}, clamp_mode={cfg['clamp_mode']}"
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=1e-6,
    )

    best_val = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            residual_weight=lw["residual_weight"],
            diff_weight=lw["diff_weight"],
        )
        val_loss = run_epoch(
            model,
            val_loader,
            None,
            device,
            residual_weight=lw["residual_weight"],
            diff_weight=lw["diff_weight"],
        )
        scheduler.step(val_loss)
        cur_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:3d}  train_loss={train_loss:.6f}  "
            f"val_loss={val_loss:.6f}  lr={cur_lr:.2e}"
        )

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{task}.pt"

    checkpoint = {
        "task": task,
        "model_type": model_type,
        "horizon": horizon,
        "lookback": LOOKBACK,
        "seed": seed,
        "model_state_dict": best_state,
        "feature_mean": stats.feature_mean.tolist(),
        "feature_std": stats.feature_std.tolist(),
        "cov_mean": stats.cov_mean.tolist(),
        "cov_std": stats.cov_std.tolist(),
        "target_mean": stats.target_mean,
        "target_std": stats.target_std,
        "feature_cols": FEATURE_COLS,
        "cov_cols": COV_COLS,
        "model_config": cfg,
        "training_strategy": {
            "baseline": "yearly_analog_weekday_recent_blend",
            "loss": (
                f"forecast + {lw['residual_weight']} residual + "
                f"{lw['diff_weight']} first_difference"
            ),
            "lr": lr,
            "loss_weights": lw,
        },
        "meta": meta,
        "best_val_loss": best_val,
    }
    torch.save(checkpoint, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path} (best_val={best_val:.6f})")

    meta_path = out_dir / f"{task}_meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {**meta, "seed": seed, "model_type": model_type, "best_val_loss": best_val},
            f,
            indent=2,
            default=str,
        )
    print(f"Saved meta: {meta_path}")

    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train power forecast model")
    parser.add_argument("--task", choices=["short", "long"], required=True)
    parser.add_argument("--model", choices=list(MODEL_TYPES), default="lstm")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="Directory to save checkpoints (default: hw/checkpoints/{model})",
    )
    args = parser.parse_args()
    train(
        args.task,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        ckpt_dir=args.ckpt_dir,
        model_type=args.model,
    )


if __name__ == "__main__":
    main()
