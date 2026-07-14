"""Configuration for 90/365-day power forecasting."""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

DAILY_POWER_PATH = DATA_DIR / "daily_power.csv"
WEATHER_PATH = DATA_DIR / "weather.csv"

LOOKBACK = 90
H_SHORT = 90
H_LONG = 365
TEST_BLOCK_SHORT = LOOKBACK + H_SHORT  # 180
TEST_BLOCK_LONG = LOOKBACK + H_LONG  # 455

TARGET_COL = "global_active_power"

POWER_COLS = [
    "global_active_power",
    "global_reactive_power",
    "sub_metering_1",
    "sub_metering_2",
    "sub_metering_3",
    "voltage",
    "global_intensity",
    "sub_metering_remainder",
]

CALENDAR_COLS = [
    "day_of_week",
    "month",
    "day_of_year",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
]

WEATHER_COLS = [
    "RR",
    "TM",
    "NBJRR1",
    "NBJRR5",
    "NBJRR10",
    "NBJBROU",
]

# Historical encoder inputs
FEATURE_COLS = POWER_COLS + CALENDAR_COLS + WEATHER_COLS

# Known future covariates for each forecast step (no power leakage)
COV_COLS = CALENDAR_COLS + WEATHER_COLS

VAL_WINDOW = 90

# Tuned for CPU/GPU training
MODEL_HIDDEN = 128
MODEL_LAYERS = 2
MODEL_DROPOUT = 0.15
MODEL_BIDIRECTIONAL = True
MODEL_ATTN_DIM = 64

# Time-series Transformer hyperparameters
MODEL_TYPES = ("lstm", "transformer", "mstfn")
TF_D_MODEL = 128
TF_NHEAD = 4
TF_ENC_LAYERS = 2
TF_DEC_LAYERS = 2
TF_FFN = 256
TF_DROPOUT = 0.15
TF_STEP_DIM = 32
TF_LR = 3e-4
# Short: split cov modalities + local pattern; no amp clamp; keep parallel (non-AR) decoder.
# Long: damp weather/residual, keep amp clamp — do not chase daily spikes over 365 days.
TF_SHORT = {
    "dropout": 0.10,
    "residual_scale": 1.45,
    "amp_ratio": 2.0,
    "local_kernel": 3,
    "local_scale": 1.0,
    "weather_scale": 0.85,
    "clamp_mode": "none",
    "lr": 3e-4,
}
TF_LONG = {
    "dropout": 0.22,
    "residual_scale": 0.50,
    "amp_ratio": 0.50,
    "local_kernel": 5,
    "local_scale": 0.70,
    "weather_scale": 0.35,
    "clamp_mode": "full",
    "lr": 2e-4,
}
TF_LOSS_SHORT = {"residual_weight": 0.55, "diff_weight": 0.38}
TF_LOSS_LONG = {"residual_weight": 0.12, "diff_weight": 0.04}

# Multi-Scale Temporal Fusion Network (MSTFN)
MSTFN_D_MODEL = 128
MSTFN_NHEAD = 4
MSTFN_POWER_LAYERS = 2
MSTFN_TREND_LAYERS = 2
MSTFN_FFN = 256
MSTFN_RES_HIDDEN = 128
MSTFN_DROPOUT = 0.15
MSTFN_LR = 3e-4
# Short: prioritize trend/level over HF residual (fix wrong short trend / early under-level).
# Long: full amp clamp + weak residual to avoid summer collapse to ~0.
MSTFN_SHORT = {
    "trend_alpha": 1.15,
    "residual_beta": 1.30,
    "amp_ratio": 2.50,
    "weather_scale": 0.60,
    "res_hidden": 128,
    "res_kernel": 1,
    "res_direct_scale": 0.35,
    "trend_layers": 3,
    "calendar_pool": "last",
    "use_recent_level": True,
    "dropout": 0.10,
    "clamp_mode": "none",
    "zero_init_residual": False,
}
MSTFN_LONG = {
    "trend_alpha": 0.85,
    "residual_beta": 0.35,
    "amp_ratio": 0.50,
    "weather_scale": 0.40,
    "res_hidden": 64,
    "res_kernel": 3,
    "res_direct_scale": 0.0,
    "trend_layers": 2,
    "calendar_pool": "mean",
    "use_recent_level": False,
    "dropout": 0.20,
    "clamp_mode": "full",
    "zero_init_residual": True,
}
MSTFN_LOSS_SHORT = {"residual_weight": 0.35, "diff_weight": 0.22}
MSTFN_LOSS_LONG = {"residual_weight": 0.12, "diff_weight": 0.05}

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 80
PATIENCE = 12
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 5
GRAD_CLIP = 1.0
HUBER_DELTA = 1.0
LOSS_MAE_WEIGHT = 0.3
SEED = 42
TORCH_NUM_THREADS = 8


def model_checkpoint_dir(model_type: str = "lstm") -> Path:
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unknown model_type={model_type}; expected one of {MODEL_TYPES}")
    return CHECKPOINT_DIR / model_type


def model_experiment_dir(model_type: str = "lstm") -> Path:
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unknown model_type={model_type}; expected one of {MODEL_TYPES}")
    if model_type == "transformer":
        return OUTPUT_DIR / "experiments_2"
    if model_type == "mstfn":
        return OUTPUT_DIR / "experiments_3"
    return OUTPUT_DIR / "experiments_lstm"
