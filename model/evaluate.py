"""Evaluate trained models on the held-out test sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import CHECKPOINT_DIR, LOOKBACK, MODEL_TYPES, OUTPUT_DIR, model_checkpoint_dir
from dataset import NormalizationStats, PowerForecastDataset, get_test_anchor
from features import build_feature_table
from model import build_model


def resolve_ckpt_dir(model_type: str | None, ckpt_dir: Path | None) -> Path:
    if ckpt_dir is not None:
        return Path(ckpt_dir)
    if model_type is not None:
        return model_checkpoint_dir(model_type)
    # Backward compatible: prefer model-specific dirs, then flat checkpoints/.
    for candidate in (
        model_checkpoint_dir("lstm"),
        model_checkpoint_dir("transformer"),
        model_checkpoint_dir("mstfn"),
        CHECKPOINT_DIR,
    ):
        if any(candidate.glob("*.pt")):
            return candidate
    return model_checkpoint_dir("lstm")


def load_checkpoint(
    task: str,
    ckpt_dir: Path | None = None,
    model_type: str | None = None,
) -> dict:
    root = resolve_ckpt_dir(model_type, ckpt_dir)
    path = root / f"{task}.pt"
    if not path.exists() and ckpt_dir is None and model_type is None:
        # Legacy flat path used before model-specific dirs.
        legacy = CHECKPOINT_DIR / f"{task}.pt"
        if legacy.exists():
            path = legacy
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def build_model_from_checkpoint(ckpt: dict) -> tuple[torch.nn.Module, NormalizationStats]:
    stats = NormalizationStats(
        feature_mean=np.array(ckpt["feature_mean"]),
        feature_std=np.array(ckpt["feature_std"]),
        cov_mean=np.array(ckpt["cov_mean"]),
        cov_std=np.array(ckpt["cov_std"]),
        target_mean=ckpt["target_mean"],
        target_std=ckpt["target_std"],
    )
    cfg = dict(ckpt.get("model_config", {}))
    model_type = ckpt.get("model_type")
    if model_type not in MODEL_TYPES:
        if "power_layers" in cfg or "res_hidden" in cfg:
            model_type = "mstfn"
        elif "d_model" in cfg:
            model_type = "transformer"
        else:
            model_type = "lstm"

    n_features = cfg.pop("n_features", len(ckpt["feature_cols"]))
    n_cov = cfg.pop("n_cov", len(ckpt.get("cov_cols", [])))
    horizon = cfg.pop("horizon", ckpt["horizon"])
    if model_type == "lstm":
        keep = ("hidden_size", "num_layers", "dropout", "bidirectional", "attn_dim")
    elif model_type == "mstfn":
        keep = (
            "n_power",
            "n_calendar",
            "n_weather",
            "d_model",
            "nhead",
            "power_layers",
            "trend_layers",
            "dim_feedforward",
            "res_hidden",
            "dropout",
            "trend_alpha",
            "residual_beta",
            "amp_ratio",
            "weather_scale",
            "clamp_mode",
            "zero_init_residual",
            "res_kernel",
            "res_direct_scale",
            "calendar_pool",
            "use_recent_level",
        )
    else:
        keep = (
            "n_calendar",
            "n_weather",
            "d_model",
            "nhead",
            "num_encoder_layers",
            "num_decoder_layers",
            "dim_feedforward",
            "dropout",
            "step_dim",
            "residual_scale",
            "amp_ratio",
            "local_kernel",
            "local_scale",
            "weather_scale",
            "clamp_mode",
        )
    cfg = {k: v for k, v in cfg.items() if k in keep}
    model = build_model(
        model_type,
        n_features=n_features,
        n_cov=n_cov,
        horizon=horizon,
        **cfg,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, stats


def compute_metrics(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = mask > 0
    if valid.sum() == 0:
        return {
            "mae": float("nan"),
            "mse": float("nan"),
            "rmse": float("nan"),
            "mape": float("nan"),
            "n_valid": 0,
        }

    p = pred[valid]
    t = true[valid]
    err = p - t
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mape = float(np.mean(np.abs(err / np.clip(t, 1e-8, None))) * 100)
    return {"mae": mae, "mse": mse, "rmse": rmse, "mape": mape, "n_valid": int(valid.sum())}


def evaluate_task(
    task: str,
    save_plot: bool = True,
    ckpt_dir: Path | None = None,
    plot_dir: Path | None = None,
    model_type: str | None = None,
) -> dict:
    ckpt = load_checkpoint(task, ckpt_dir=ckpt_dir, model_type=model_type)
    model, stats = build_model_from_checkpoint(ckpt)
    horizon = ckpt["horizon"]
    resolved_model = ckpt.get("model_type", model_type or "lstm")

    df = build_feature_table()
    test_anchor = get_test_anchor(len(df), horizon)
    test_ds = PowerForecastDataset(df, [test_anchor], horizon, stats=stats)

    sample = test_ds[0]
    x = sample["x"].unsqueeze(0)
    y_cov = sample["y_cov"].unsqueeze(0)
    y_base = sample["y_base"].unsqueeze(0)
    y = sample["y"].squeeze(-1).numpy()
    y_mask = sample["y_mask"].numpy()

    with torch.no_grad():
        pred_norm = model(x, y_cov, y_base).squeeze(0).squeeze(-1).numpy()

    pred = stats.denormalize_y(pred_norm)
    true = stats.denormalize_y(y)

    metrics = compute_metrics(pred, true, y_mask)
    metrics["task"] = task
    metrics["model"] = resolved_model
    metrics["horizon"] = horizon
    metrics["test_anchor"] = test_anchor
    metrics["test_block_days"] = LOOKBACK + horizon
    metrics["seed"] = ckpt.get("seed")

    print(f"\n=== Test evaluation: {resolved_model}/{task} (horizon={horizon}) ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    if save_plot:
        out_dir = Path(plot_dir) if plot_dir is not None else OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        dates = df["date"].iloc[test_anchor : test_anchor + horizon]
        valid = y_mask > 0

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(dates, true, label="Actual", color="C0", linewidth=1.5)
        ax.plot(dates, pred, label="Predicted", color="C1", linewidth=1.5, linestyle="--")
        if not valid.all():
            missing_dates = dates[~valid.astype(bool)]
            ax.scatter(
                missing_dates,
                [true[valid].max() if valid.any() else true.max()] * len(missing_dates),
                marker="x",
                color="red",
                s=20,
                label="Missing (excluded from loss)",
            )
        ax.set_title(f"Test forecast: {resolved_model} {task}-term ({horizon} days)")
        ax.set_xlabel("Date")
        ax.set_ylabel("Global active power")
        ax.legend()
        fig.autofmt_xdate()
        plot_path = out_dir / f"test_{task}_{resolved_model}.png"
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  plot: {plot_path}")
        metrics["plot_path"] = str(plot_path)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate power forecast models")
    parser.add_argument("--task", choices=["short", "long", "both"], default="both")
    parser.add_argument("--model", choices=list(MODEL_TYPES), default=None)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="Directory containing {task}.pt checkpoints",
    )
    args = parser.parse_args()

    tasks = ["short", "long"] if args.task == "both" else [args.task]
    results = {}
    for task in tasks:
        results[task] = evaluate_task(
            task,
            save_plot=not args.no_plot,
            ckpt_dir=args.ckpt_dir,
            model_type=args.model,
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = args.model or "auto"
    out_path = OUTPUT_DIR / f"test_metrics_{suffix}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nMetrics saved: {out_path}")


if __name__ == "__main__":
    main()
