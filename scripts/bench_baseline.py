"""Бенчмарк суточных моделей (SeasonalBaseline, LGBMDiurnalBaseline) на HydroShare.

Строгий временной сплит без перемешивания:
- Обучение: 2020–2021 гг. по всем 5 станциям Logan River Observatory (только `label == False`).
- Тест: 2022–2024 гг. на удержанных станциях/годах (`LR_WaterLab_AA:2023`, `LR_MainStreet_BA:2024`,
  `LR_TG_BA:2022`, `BSF_CONF_BA:2024`).

Сравнивает 3 варианта подачи сигнала в `MadDetector`:
  1. `raw`: исходные ряды;
  2. `seasonal`: остатки `SeasonalBaseline`;
  3. `lgbm`: остатки `LGBMDiurnalBaseline`.

Сохраняет метрики и график ложных тревог по часам суток MST в `exports/`.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from riverml.datasets.load import CHANNELS, load_dataset
from riverml.detect.evaluate import noise_eps, score_events, segments
from riverml.detect.mad import MadParams, run_detector
from riverml.models.baseline import LGBMDiurnalBaseline, SeasonalBaseline

ROOT = Path(__file__).resolve().parent.parent
EXTERNAL = ROOT / "data" / "external"
CONFIG = ROOT / "configs" / "detector.yaml"
EXPORTS = ROOT / "exports"
MODELS_DIR = EXPORTS / "models"

TRAIN_DATASETS: tuple[str, ...] = (
    "BSF_CONF_BA:2020",
    "BSF_CONF_BA:2021",
    "LR_MainStreet_BA:2020",
    "LR_MainStreet_BA:2021",
    "LR_Mendon_AA:2020",
    "LR_Mendon_AA:2021",
    "LR_TG_BA:2020",
    "LR_TG_BA:2021",
    "LR_WaterLab_AA:2020",
    "LR_WaterLab_AA:2021",
)

TEST_DATASETS: tuple[str, ...] = (
    "LR_WaterLab_AA:2023",
    "LR_MainStreet_BA:2024",
    "LR_TG_BA:2022",
    "BSF_CONF_BA:2024",
)

TARGET_CHANNELS: tuple[str, ...] = ("ph", "t_water")
TOL = 10


def load_base_params() -> MadParams:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return MadParams(
        window=int(cfg["window"]),
        k=float(cfg["k"]),
        consec=int(cfg["consec"]),
        min_channels=int(cfg["min_channels"]),
        max_freeze=int(cfg["max_freeze"]),
        eps={k: float(v) for k, v in cfg["eps"].items()},
    )


def _step_hours(index: pd.DatetimeIndex) -> float:
    dt = pd.Series(index).diff().median()
    if pd.isna(dt):
        return 0.25
    return float(dt.total_seconds()) / 3600.0


def evaluate_detector(
    raw_df: pd.DataFrame,
    signal_df: pd.DataFrame,
    base: MadParams,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Запускает `MadDetector` на `signal_df` с `eps = noise_eps(signal_df)` и считает метрики."""
    est = noise_eps(signal_df, CHANNELS, window=base.window)
    params = replace(base, eps={**base.eps, **est})
    vals = signal_df[list(CHANNELS)].to_numpy(dtype=np.float64)
    alarm = run_detector(vals, CHANNELS, params) == 2

    label = raw_df["label"].to_numpy(dtype=bool)
    m = score_events(alarm, label, raw_df.index, tol=TOL)

    events = segments(label)
    covered = np.zeros(len(label), dtype=bool)
    for s, e in events:
        covered[max(0, s - TOL) : min(len(label) - 1, e + TOL) + 1] = True

    onsets = np.flatnonzero(np.diff(np.concatenate([[0], alarm.astype(np.int8)])) == 1)
    fa_onsets = onsets[~covered[onsets]] if onsets.size else np.array([], dtype=np.int64)

    mst_hour = raw_df.index.tz_convert("Etc/GMT+7").hour.to_numpy()
    step_h = _step_hours(raw_df.index)

    fa_by_hour = np.bincount(mst_hour[fa_onsets], minlength=24).astype(float)
    normal_hours_by_hour = np.bincount(mst_hour[~covered], minlength=24).astype(float) * step_h

    morn_mask = (mst_hour >= 8) & (mst_hour < 15)
    fa_morning = int(fa_by_hour[8:15].sum())
    morning_hours = float((~covered & morn_mask).sum()) * step_h
    fa_morning_per_hour = fa_morning / morning_hours if morning_hours > 0 else float("nan")
    morning_share = fa_morning / m.false_alarms if m.false_alarms > 0 else 0.0

    row = {
        **asdict(m),
        "fa_morning": fa_morning,
        "fa_morning_per_hour": fa_morning_per_hour,
        "morning_share": morning_share,
        "eps_ph": float(params.eps["ph"]),
        "eps_t_water": float(params.eps["t_water"]),
    }
    return row, fa_by_hour, normal_hours_by_hour


def compute_mae(raw_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict[str, float]:
    norm = ~raw_df["label"].to_numpy(dtype=bool)
    out = {}
    for ch in TARGET_CHANNELS:
        diff = (raw_df.loc[norm, ch] - pred_df.loc[norm, ch]).abs().dropna()
        out[ch] = float(diff.mean()) if not diff.empty else float("nan")
    return out


def plot_fa_by_hour(
    hourly_stats: dict[str, dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    hours = np.arange(24)
    variants = [
        ("raw", "raw MAD", "#d62728", "-o"),
        ("seasonal", "seasonal + MAD", "#1f77b4", "-s"),
        ("lgbm", "lgbm + MAD", "#2ca02c", "-^"),
    ]

    datasets = list(hourly_stats.keys())
    ncols = 2
    nrows = (len(datasets) + 2) // 2  # +1 для суммарного графика
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4.2 * nrows), sharey=False)
    axes_flat = axes.ravel()

    # Панель 0: суммарно по всем тестовым станциям
    ax0 = axes_flat[0]
    ax0.axvspan(7.5, 14.5, color="#ffeb99", alpha=0.45, label="Утро 08–15 MST")
    for key, label, color, fmt in variants:
        fa_tot = sum(hourly_stats[ds][f"{key}_fa"] for ds in datasets)
        hr_tot = sum(hourly_stats[ds][f"{key}_hr"] for ds in datasets)
        rate = np.divide(fa_tot, hr_tot, out=np.zeros_like(fa_tot), where=hr_tot > 0)
        ax0.plot(hours, rate, fmt, color=color, linewidth=1.8, markersize=4, label=label)
    ax0.set_title("Суммарно по всем тестовым станциям", fontsize=10, fontweight="bold")
    ax0.set_xticks(hours[::2])
    ax0.set_xlabel("Час суток (MST, UTC-7)")
    ax0.set_ylabel("Ложные тревоги / час")
    ax0.grid(alpha=0.3)
    ax0.legend(fontsize=8, loc="upper left")

    # Панели по каждой станции
    for idx, ds in enumerate(datasets, start=1):
        ax = axes_flat[idx]
        ax.axvspan(7.5, 14.5, color="#ffeb99", alpha=0.45)
        for key, label, color, fmt in variants:
            fa = hourly_stats[ds][f"{key}_fa"]
            hr = hourly_stats[ds][f"{key}_hr"]
            rate = np.divide(fa, hr, out=np.zeros_like(fa), where=hr > 0)
            ax.plot(hours, rate, fmt, color=color, linewidth=1.6, markersize=3.5, label=label)
        ax.set_title(ds, fontsize=10)
        ax.set_xticks(hours[::2])
        ax.set_xlabel("Час суток (MST, UTC-7)")
        ax.set_ylabel("Ложные тревоги / час")
        ax.grid(alpha=0.3)

    for j in range(len(datasets) + 1, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Ложные тревоги MAD-детектора по часам суток (HydroShare)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    EXPORTS.mkdir(parents=True, exist_ok=True)
    base_params = load_base_params()

    print(f"Загрузка train-выборки ({len(TRAIN_DATASETS)} рядов, 2020–2021)...")
    train_frames = [load_dataset(f"hydroshare:{ds}", EXTERNAL) for ds in TRAIN_DATASETS]
    train_norm_rows = sum(int((~df["label"]).sum()) for df in train_frames)
    print(f"Нормальных точек (label == False) в обучении: {train_norm_rows}")

    seasonal = SeasonalBaseline(channels=TARGET_CHANNELS).fit(train_frames)
    lgbm = LGBMDiurnalBaseline(channels=TARGET_CHANNELS).fit(train_frames)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(lgbm, MODELS_DIR / "baseline_lgbm.pkl")
    joblib.dump(seasonal, MODELS_DIR / "baseline_seasonal.pkl")
    print(f"Модели сохранены в {MODELS_DIR}")

    metric_rows = []
    mae_rows = []
    hourly_stats: dict[str, dict[str, np.ndarray]] = {}

    for ds in TEST_DATASETS:
        df = load_dataset(f"hydroshare:{ds}", EXTERNAL)
        pred_seas = seasonal.predict(df)
        pred_lgbm = lgbm.predict(df)

        res_seas = seasonal.residuals(df)
        res_lgbm = lgbm.residuals(df)

        mae_s = compute_mae(df, pred_seas)
        mae_l = compute_mae(df, pred_lgbm)
        mae_rows.append(
            {
                "dataset": ds,
                "seasonal_mae_ph": mae_s["ph"],
                "lgbm_mae_ph": mae_l["ph"],
                "seasonal_mae_t_water": mae_s["t_water"],
                "lgbm_mae_t_water": mae_l["t_water"],
            }
        )

        ds_hourly: dict[str, np.ndarray] = {}
        for variant, sig_df in (("raw", df), ("seasonal", res_seas), ("lgbm", res_lgbm)):
            row, fa_h, hr_h = evaluate_detector(df, sig_df, base_params)
            metric_rows.append({"dataset": ds, "variant": variant, **row})
            ds_hourly[f"{variant}_fa"] = fa_h
            ds_hourly[f"{variant}_hr"] = hr_h
        hourly_stats[ds] = ds_hourly

    metrics_df = pd.DataFrame(metric_rows)
    mae_df = pd.DataFrame(mae_rows)

    imp_rows = []
    for ch in TARGET_CHANNELS:
        for feat, imp in lgbm.top_features(ch, n=20):
            imp_rows.append({"channel": ch, "feature": feat, "importance": imp})
    imp_df = pd.DataFrame(imp_rows)

    metrics_df.to_csv(EXPORTS / "baseline_metrics.csv", index=False)
    mae_df.to_csv(EXPORTS / "baseline_mae.csv", index=False)
    imp_df.to_csv(EXPORTS / "baseline_feature_importance.csv", index=False)
    plot_fa_by_hour(hourly_stats, EXPORTS / "baseline_fa_by_hour.png")

    print("\n=== DETECTOR COMPARISON (configs/detector.yaml + noise_eps) ===")
    cols = [
        "dataset", "variant", "n_events", "detected", "recall", "precision",
        "false_alarms", "false_alarms_per_hour", "fa_morning",
        "fa_morning_per_hour", "morning_share",
    ]
    print(metrics_df[cols].to_string(index=False))

    print("\n=== NORMAL-POINT PREDICTION MAE ===")
    print(mae_df.to_string(index=False))

    print("\n=== LGBM TOP FEATURES ===")
    for ch in TARGET_CHANNELS:
        print(f"Channel {ch}:")
        print(imp_df[imp_df["channel"] == ch].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
