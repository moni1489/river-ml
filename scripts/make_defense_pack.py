"""Генерация презентационного пакета графиков (1600x900) и сводки цифр для защиты.

Выходной каталог: `exports/defense/`:
  - sampling.png
  - detector.png
  - diurnal.png
  - camera_real.png
  - pipeline.png
  - numbers.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ROOT / "exports"
DEFENSE = EXPORTS / "defense"
DATA = ROOT / "data"
CONFIGS = ROOT / "configs"
EXTERNAL = DATA / "external"

# Позволяем импортировать вспомогательные функции из scripts/
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from bench_baseline import TEST_DATASETS, evaluate_detector, load_base_params  # noqa: E402
from label_from_schedule import detect_step_offsets  # noqa: E402
from riverml.datasets.load import load_dataset  # noqa: E402

FIGSIZE = (16, 9)
DPI = 100

C_BLUE = "#1f77b4"
C_GREEN = "#2ca02c"
C_RED = "#d62728"
C_ORANGE = "#ff7f0e"
C_PURPLE = "#7f3c8d"
C_GRAY = "#5c6670"
C_BG = "#ffffff"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": C_BG,
            "axes.facecolor": C_BG,
            "axes.edgecolor": "#cbd2d9",
            "axes.linewidth": 1.1,
            "font.size": 14,
            "axes.titlesize": 17,
            "axes.titleweight": "bold",
            "axes.labelsize": 14,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 13,
            "figure.titlesize": 22,
            "figure.titleweight": "bold",
        }
    )


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.28, linestyle="--")


def make_sampling(out_path: Path) -> dict:
    sim = json.loads((EXPORTS / "sampling_sim.json").read_text(encoding="utf-8"))
    assump = sim["assumptions"]
    post = sim["continuous_post"]
    periods = sim["periods"]

    labels = [f"Отбор раз в {int(p['period_days'])} дн." for p in periods] + [
        f"Пост 24/7\n(задержка {int(post['post_delay_s'])} с)"
    ]
    p_mc_pct = [p["p_mc"] * 100.0 for p in periods] + [post["p_detect_mc"] * 100.0]
    missed_yr = [p["expected_missed_per_year_mc"] for p in periods] + [post["expected_missed_per_year_mc"]]
    colors = [C_RED, C_RED, "#9b1c1c", C_GREEN]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE, dpi=DPI)
    x = np.arange(len(labels))

    bars1 = ax1.bar(x, p_mc_pct, color=colors, width=0.58, edgecolor="#222", linewidth=0.8)
    _clean_ax(ax1)
    ax1.set_xticks(x, labels)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Вероятность поймать сброс, %")
    ax1.set_title("Вероятность обнаружения (Монте-Карло, 10⁵ лет)")
    for b, val in zip(bars1, p_mc_pct):
        txt = f"{val:.2f}%" if val < 10 else f"{val:.1f}%"
        ax1.text(b.get_x() + b.get_width() / 2, val + 2.5, txt, ha="center", va="bottom", fontsize=15, fontweight="bold")

    bars2 = ax2.bar(x, missed_yr, color=colors, width=0.58, edgecolor="#222", linewidth=0.8)
    _clean_ax(ax2)
    ax2.set_xticks(x, labels)
    ax2.set_ylim(0, max(missed_yr) * 1.22)
    ax2.set_ylabel("Пропущенных сбросов в год (из 24)")
    ax2.set_title("Ожидаемое число пропущенных сбросов / год")
    for b, val in zip(bars2, missed_yr):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.6, f"{val:.2f}", ha="center", va="bottom", fontsize=15, fontweight="bold")

    fig.suptitle("Минуты вместо недель: ручной отбор проб против непрерывного поста", y=0.97)
    fig.text(
        0.5,
        0.915,
        f"Пуассоновский поток сбросов λ = {assump['lambda_per_month']:.0f}/мес (24/год), "
        f"длительность LogNormal (медиана {assump['median_duration_hours']:.0f} ч, E[d] = {assump['expected_duration_hours']:.2f} ч)",
        ha="center",
        fontsize=14,
        color=C_GRAY,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.89))
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return sim


def make_detector(out_path: Path) -> dict:
    trade = pd.read_csv(EXPORTS / "tradeoff_curve.csv")
    all_grid = pd.read_csv(EXPORTS / "all_channels" / "tune_grid_gecco2018.csv")
    eval_sum = pd.read_csv(EXPORTS / "evaluate_summary.csv")
    main_p = json.loads((EXPORTS / "detector_params.json").read_text(encoding="utf-8"))
    all_p = json.loads((EXPORTS / "all_channels" / "detector_params.json").read_text(encoding="utf-8"))

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    _clean_ax(ax)

    styles = {
        "gecco2017": ("GECCO 2017 (4 канала)", C_GRAY, "--s"),
        "gecco2018": ("GECCO 2018 (4 канала, tune)", C_BLUE, "-o"),
        "gecco2019": ("GECCO 2019 (4 канала)", C_ORANGE, "-^"),
    }
    for ds, (label, col, fmt) in styles.items():
        sub = trade[(trade["dataset"] == ds) & (trade["consec"] == 5)].sort_values("false_alarms_per_hour")
        ax.plot(sub["false_alarms_per_hour"], sub["recall"] * 100.0, fmt, color=col, linewidth=2.2, markersize=7, label=label)

    sub_all = all_grid[(all_grid["consec"] == 5) & (all_grid["max_freeze"] == 120)].sort_values("false_alarms_per_hour")
    ax.plot(
        sub_all["false_alarms_per_hour"],
        sub_all["recall"] * 100.0,
        "-D",
        color=C_GREEN,
        linewidth=2.4,
        markersize=7,
        label="GECCO 2018 (--all-channels, 9 каналов)",
    )

    # Целевые линии
    ax.axvline(0.05, color=C_RED, linestyle=":", linewidth=2.0, label="Порог ложных тревог ≤ 0.05 / час")
    ax.axhline(70.0, color=C_PURPLE, linestyle=":", linewidth=2.0, label="Целевой recall ≥ 70%")

    # Выбранная точка (основной режим gecco2018)
    mx, my = main_p["false_alarms_per_hour"], main_p["event_recall"] * 100.0
    ax.scatter([mx], [my], s=260, marker="*", color=C_BLUE, edgecolor="#111", zorder=6)
    ax.annotate(
        f"Выбрано (4 канала): k={main_p['k']:g}, consec={main_p['consec']}, freeze={main_p['max_freeze']}\n"
        f"Recall = {my:.1f}%, FA = {mx:.3f}/ч",
        xy=(mx, my),
        xytext=(mx * 2.1, my - 13.0),
        fontsize=13,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="#eef5fc", ec=C_BLUE),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.6),
    )

    # Выбранная точка (--all-channels gecco2018)
    ax_x, ax_y = all_p["false_alarms_per_hour"], all_p["event_recall"] * 100.0
    ax.scatter([ax_x], [ax_y], s=260, marker="*", color=C_GREEN, edgecolor="#111", zorder=6)
    ax.annotate(
        f"Выбрано (9 каналов): k={all_p['k']:g}, consec={all_p['consec']}, freeze={all_p['max_freeze']}\n"
        f"Recall = {ax_y:.1f}%, FA = {ax_x:.3f}/ч",
        xy=(ax_x, ax_y),
        xytext=(ax_x * 1.9, 75.5),
        fontsize=13,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="#edf7ed", ec=C_GREEN),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.6),
    )

    # Точка gecco2019 при выбранных параметрах
    r19 = eval_sum[(eval_sum["mode"] == "main") & (eval_sum["dataset"] == "gecco2019")].iloc[0]
    ax.scatter([r19["false_alarms_per_hour"]], [r19["recall"] * 100.0], s=180, marker="*", color=C_ORANGE, edgecolor="#111", zorder=6)

    ax.set_xscale("log")
    ax.set_xlim(0.0025, 1.2)
    ax.set_ylim(25, 105)
    ax.set_xlabel("Ложные тревоги в час (лог. шкала)")
    ax.set_ylabel("Доля пойманных событий (Recall), %")
    ax.set_title("MAD-детектор на GECCO: компромисс «ложные тревоги vs полнота» (consec=5)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)

    return {"main_params": main_p, "all_channels_params": all_p, "eval_summary": eval_sum.to_dict(orient="records")}


def make_diurnal(out_path: Path) -> dict:
    metrics = pd.read_csv(EXPORTS / "baseline_metrics.csv")
    mae_df = pd.read_csv(EXPORTS / "baseline_mae.csv")

    base_params = load_base_params()
    seasonal = joblib.load(EXPORTS / "models" / "baseline_seasonal.pkl")
    lgbm = joblib.load(EXPORTS / "models" / "baseline_lgbm.pkl")

    fa_sum = {k: np.zeros(24, dtype=float) for k in ("raw", "seasonal", "lgbm")}
    hr_sum = {k: np.zeros(24, dtype=float) for k in ("raw", "seasonal", "lgbm")}

    for ds in TEST_DATASETS:
        df = load_dataset(f"hydroshare:{ds}", EXTERNAL)
        for key, sig_df in (("raw", df), ("seasonal", seasonal.residuals(df)), ("lgbm", lgbm.residuals(df))):
            _, fa_h, hr_h = evaluate_detector(df, sig_df, base_params)
            fa_sum[key] += fa_h
            hr_sum[key] += hr_h

    hours = np.arange(24)
    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    _clean_ax(ax)

    ax.axvspan(7.5, 14.5, color="#fff2b2", alpha=0.55, label="Утренний подъём pH / прогрев (08–15 MST)")
    series_cfg = [
        ("raw", "Без модели (raw MAD)", C_RED, "-o"),
        ("seasonal", "Профиль по часу суток (seasonal + MAD)", C_BLUE, "-s"),
        ("lgbm", "LightGBM суточный ход (lgbm + MAD)", C_GREEN, "-^"),
    ]
    for key, label, col, fmt in series_cfg:
        rate = np.divide(fa_sum[key], hr_sum[key], out=np.zeros(24), where=hr_sum[key] > 0)
        ax.plot(hours, rate, fmt, color=col, linewidth=2.6, markersize=7, label=label)

    tot_by_var = metrics.groupby("variant")[["false_alarms", "fa_morning"]].sum()
    raw_fa = int(tot_by_var.loc["raw", "false_alarms"])
    seas_fa = int(tot_by_var.loc["seasonal", "false_alarms"])
    lgbm_fa = int(tot_by_var.loc["lgbm", "false_alarms"])
    raw_morn = int(tot_by_var.loc["raw", "fa_morning"])
    lgbm_morn = int(tot_by_var.loc["lgbm", "fa_morning"])

    red_total_pct = (1.0 - lgbm_fa / raw_fa) * 100.0
    red_morn_pct = (1.0 - lgbm_morn / raw_morn) * 100.0

    ax.text(
        0.98,
        0.94,
        f"−{red_total_pct:.1f}% ложных тревог всего ({raw_fa} → {lgbm_fa})\n"
        f"−{red_morn_pct:.1f}% ложных тревог утром 08–15 ({raw_morn} → {lgbm_morn})",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=15,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.55", fc="#edf7ed", ec=C_GREEN, lw=1.8),
    )

    ax.set_xticks(hours)
    ax.set_xlabel("Местный час суток (MST, UTC−7)")
    ax.set_ylabel("Ложные тревоги / час")
    ax.set_title("Суточная модель снимает утренние ложные тревоги (4 станции HydroShare, 2022–2024)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)

    return {
        "totals": {
            "raw_fa": raw_fa,
            "seasonal_fa": seas_fa,
            "lgbm_fa": lgbm_fa,
            "raw_fa_morning": raw_morn,
            "lgbm_fa_morning": lgbm_morn,
            "lgbm_total_reduction_pct": red_total_pct,
            "lgbm_morning_reduction_pct": red_morn_pct,
        },
        "mae": mae_df.to_dict(orient="records"),
    }


def _load_real_cam(path: Path, max_duration: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    t0 = float(rows[0]["recv_ts"])
    if max_duration is not None:
        rows = [r for r in rows if (float(r["recv_ts"]) - t0) <= max_duration + 1e-9]
    ts = np.array([float(r["recv_ts"]) - t0 for r in rows], dtype=float)
    de = np.array([float(r["dE"]) for r in rows], dtype=float)
    de_raw = np.array([float(r.get("dE_raw", r["dE"])) for r in rows], dtype=float)
    turb = np.array([float(r["turbidity"]) for r in rows], dtype=float)
    turb_raw = np.array([float(r.get("turbidity_raw", r["turbidity"])) for r in rows], dtype=float)
    return ts, de, de_raw, turb, turb_raw


def make_camera_real(out_path: Path) -> dict:
    rules = yaml.safe_load((CONFIGS / "rules.yaml").read_text(encoding="utf-8"))
    de_thresh = float(rules["color"]["de_min"])
    turb_thresh = float(rules["turbid"]["delta_turbidity_min"])

    tea = _load_real_cam(DATA / "tea.jsonl")
    soil = _load_real_cam(DATA / "soil.jsonl", max_duration=242.0)
    turbid = _load_real_cam(DATA / "turbid.jsonl")

    tea_doses = detect_step_offsets(tea[0], tea[2], [134.0, 192.0])
    soil_doses = detect_step_offsets(soil[0], soil[2], [60.0, 120.0, 180.0])
    turbid_doses = detect_step_offsets(turbid[0], turbid[4], [60.0, 120.0, 180.0])

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, dpi=DPI, sharex=True)
    panels = [
        ("Чай (цветность, data/tea.jsonl)", tea, tea_doses, "color"),
        ("Почва / гумус (цвет, data/soil.jsonl ≤ 242 с)", soil, soil_doses, "color"),
        ("Мутность (взвесь, data/turbid.jsonl)", turbid, turbid_doses, "turbid"),
    ]

    for idx, (title, (ts, de, _, turb, turb_raw), doses, kind) in enumerate(panels):
        ax = axes[idx]
        _clean_ax(ax)
        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)

        l1 = ax.plot(ts, de, color=C_ORANGE, linewidth=2.2, label="ΔE (цвет)")
        l2 = ax_r.plot(ts, turb, color=C_BLUE, linewidth=2.2, label="Мутность (turbidity)")
        l3 = ax.axhline(de_thresh, color=C_ORANGE, linestyle="--", linewidth=1.5, alpha=0.85, label=f"Порог ΔE = {de_thresh:g}")
        l4 = ax_r.axhline(turb_thresh, color=C_BLUE, linestyle=":", linewidth=1.7, alpha=0.9, label=f"Порог мутн. = {turb_thresh:g}")

        for k_d, d in enumerate(doses, start=1):
            ax.axvline(d, color=C_RED, linestyle="-.", linewidth=1.4, alpha=0.8)
            y_top = 24.5
            ax.text(d + 2.0, y_top, f"Д{k_d}\n{d:.0f}с", color=C_RED, fontsize=11, fontweight="bold", va="top")

        ax.set_xlim(0, 245)
        ax.set_ylim(-0.5, 26.0)
        ax_r.set_ylim(-0.02, 0.70)
        ax.set_xlabel("Время от начала записи, с")
        if idx == 0:
            ax.set_ylabel("Цветовой сдвиг ΔE76", color=C_ORANGE)
        if idx == 2:
            ax_r.set_ylabel("Падение контраста (turbidity)", color=C_BLUE)
        ax.set_title(title, fontsize=14)

        lines = l1 + l2 + [l3, l4]
        labs = [ln.get_label() for ln in lines]
        leg_loc = "center left" if idx < 2 else "upper left"
        if idx == 2:
            # На 3-й панели (turbid) кривые снизу слева, а дозы сверху — легенда сверху по центру/справа не мешает Д1..Д3
            leg_loc = "lower right"
        ax.legend(lines, labs, loc=leg_loc, fontsize=11, framealpha=0.92)

    fig.suptitle(
        "Реальные стендовые испытания камеры (Iriun 1280×720, медиана по 3 кадрам)",
        y=0.965,
        fontsize=18,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.91))
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)

    return {
        "thresholds": {"color_de_min": de_thresh, "turbid_delta_turbidity_min": turb_thresh},
        "doses_auto_s": {
            "tea": [round(x, 2) for x in tea_doses],
            "soil_first_242s": [round(x, 2) for x in soil_doses],
            "turbid": [round(x, 2) for x in turbid_doses],
        },
        "max_values": {
            "tea": {"dE": float(tea[1].max()), "turbidity": float(tea[3].max())},
            "soil": {"dE": float(soil[1].max()), "turbidity": float(soil[3].max())},
            "turbid": {"dE": float(turbid[1].max()), "turbidity": float(turbid[3].max()), "turbidity_raw": float(turbid[4].max())},
        },
    }


def make_pipeline(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=fc, edgecolor=ec, linewidth=2.2,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=15, fontweight="bold", color="#111")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=12.5, color="#2d3748")

    def arrow(x1: float, y1: float, x2: float, y2: float, text: str = "", dx: float = 0.0, dy: float = 1.6) -> None:
        arr = patches.FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>,head_length=8,head_width=5",
            linewidth=2.2, color="#4a5568", mutation_scale=1.2,
        )
        ax.add_patch(arr)
        if text:
            ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, text, ha="center", va="bottom", fontsize=11.5, color=C_GRAY)

    # Входы (слева)
    box(2.0, 33, 17, 12, "Датчики ESP32", "pH, EC25, T воды,\nосвещённость (5 с)", "#ebf8ff", C_BLUE)
    box(2.0, 14, 17, 12, "Камера 1280×720", "ΔE76, turbidity, foam\n(медиана по 3 кадрам)", "#ebf8ff", C_BLUE)
    box(25.0, 3.5, 17, 8.5, "Контекст и фон", "Open-Meteo (дождь/снег)\nLightGBM суточный ход", "#f7fafc", C_GRAY)

    # Основные этапы конвейера
    box(25.0, 23.5, 17, 13, "MAD-детектор", "Остаток от сут. хода\nСкользящий MAD + freeze\nпорог k, consec тиков", "#fefcbf", C_ORANGE)
    box(47.5, 23.5, 17, 13, "Классификатор", "CatBoost / RuleClassifier\nпо окну 60 с (Δ и наклон)\n8 классов сбросов", "#e9d8fd", C_PURPLE)
    box(70.0, 23.5, 13.0, 13, "Уровни тревоги", "AlarmMachine\nGREEN → YELLOW →\nORANGE → RED\n(сдвиг при дожде)", "#fed7d7", C_RED)
    box(87.5, 23.5, 10.5, 13, "Действия", "MQTT / JSONL\nТоп-3 источника\nОтбор пробы", "#c6f6d5", C_GREEN)

    arrow(19.7, 39, 24.3, 32, "telemetry", dx=-0.3, dy=1.2)
    arrow(19.7, 20, 24.3, 27, "camera", dx=-0.2, dy=-3.2)
    arrow(33.5, 12.7, 33.5, 22.8, "ожидание / погода", dx=6.2, dy=-1.0)
    arrow(42.7, 30, 46.8, 30, "signals", dy=1.2)
    arrow(65.2, 30, 69.3, 30, "proba", dy=1.2)
    arrow(83.7, 30, 86.8, 30, "Event", dy=1.2)

    ax.text(50, 51.5, "Архитектура онлайн-поста раннего обнаружения загрязнений реки", ha="center", va="center", fontsize=21, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def main() -> None:
    _apply_style()
    DEFENSE.mkdir(parents=True, exist_ok=True)

    sim = make_sampling(DEFENSE / "sampling.png")
    det = make_detector(DEFENSE / "detector.png")
    diu = make_diurnal(DEFENSE / "diurnal.png")
    cam = make_camera_real(DEFENSE / "camera_real.png")
    make_pipeline(DEFENSE / "pipeline.png")

    card = json.loads((EXPORTS / "model_card.json").read_text(encoding="utf-8"))
    sources = json.loads((EXPORTS / "sources.json").read_text(encoding="utf-8"))

    numbers = {
        "sampling": {
            "source": "exports/sampling_sim.json",
            "params": sim["assumptions"],
            "continuous_post": sim["continuous_post"],
            "periods": [
                {
                    "period_days": p["period_days"],
                    "p_analytic": p["p_analytic"],
                    "p_mc": p["p_mc"],
                    "expected_missed_per_year_mc": p["expected_missed_per_year_mc"],
                }
                for p in sim["periods"]
            ],
        },
        "detector": {
            "sources": [
                "exports/detector_params.json",
                "exports/all_channels/detector_params.json",
                "exports/evaluate_summary.csv",
            ],
            "main_mode_gecco2018": det["main_params"],
            "all_channels_gecco2018": det["all_channels_params"],
            "evaluate_by_dataset": det["eval_summary"],
        },
        "diurnal_baseline": {
            "sources": [
                "exports/baseline_metrics.csv",
                "exports/baseline_mae.csv",
                "scripts/bench_baseline.py (train 2020-2021 -> test 2022-2024)",
            ],
            "totals": diu["totals"],
            "mae": diu["mae"],
        },
        "classifier": {
            "source": "exports/model_card.json",
            "best_model": card["best_model"],
            "model_version": card["model_version"],
            "dataset": card["dataset"],
            "macro_f1": {m: card["metrics"][m]["macro_f1"] for m in ("rules", "lgbm", "catboost")},
            "low_conc_f1": {m: card["metrics"][m]["low_conc_f1"] for m in ("rules", "lgbm", "catboost")},
        },
        "camera_real": {
            "sources": ["data/tea.jsonl", "data/soil.jsonl (t<=242s)", "data/turbid.jsonl", "configs/rules.yaml", "configs/vision.yaml"],
            **cam,
        },
        "sources_ranking": {
            "source": "exports/sources.json",
            "params": sources["params"],
            "top3_acid": sources["top3_by_event_type"]["acid"],
            "top3_foam": sources["top3_by_event_type"]["foam"],
        },
    }

    (DEFENSE / "numbers.json").write_text(json.dumps(numbers, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Defense pack generated in {DEFENSE}")


if __name__ == "__main__":
    main()
