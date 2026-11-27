"""Бенчмарк обучаемого детектора событий EventDetectorLGBM против MAD на GECCO.

Выполняет два строгих сплита по годам без утечки в будущее:
  1. Основной: обучение на gecco2017 + gecco2018 -> тест на gecco2019;
  2. Кросс-проверка: обучение на gecco2018 + gecco2019 -> тест на gecco2017.

Для каждого сплита порог вероятности подбирается строго на обучающих годах
(OOF с ограничением FA/час <= 0.05) через `riverml.detect.evaluate.score_events`.

Выходные файлы:
  - exports/event_detector.json
  - exports/defense/event_detector.png
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riverml.datasets.load import CHANNELS, load_dataset
from riverml.detect.evaluate import EventMetrics, noise_eps, score_events
from riverml.detect.mad import MadParams, run_detector
from riverml.models.event_detector import (
    EVENT_FEATURE_NAMES,
    EventDetectorLGBM,
    apply_consecutive_alarm,
    build_event_features,
)

ROOT = Path(__file__).resolve().parent.parent
EXTERNAL = ROOT / "data" / "external"
EXPORTS = ROOT / "exports"
DEFENSE = EXPORTS / "defense"
DETECTOR_PARAMS_PATH = EXPORTS / "detector_params.json"
JSON_OUT = EXPORTS / "event_detector.json"
PNG_OUT = DEFENSE / "event_detector.png"

TOL = 10
FIGSIZE = (16, 9)
DPI = 100

C_BLUE = "#1f77b4"
C_GREEN = "#2ca02c"
C_RED = "#d62728"
C_ORANGE = "#ff7f0e"
C_GRAY = "#5c6670"
C_BG = "#ffffff"

SPLITS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("main_2017_2018_to_2019", ("gecco2017", "gecco2018"), "gecco2019"),
    ("cross_2018_2019_to_2017", ("gecco2018", "gecco2019"), "gecco2017"),
)


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": C_BG,
            "axes.facecolor": C_BG,
            "axes.edgecolor": "#cbd2d9",
            "axes.linewidth": 1.1,
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11.5,
            "figure.titlesize": 20,
            "figure.titleweight": "bold",
        }
    )


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.28, linestyle="--")


def _load_mad_template() -> dict:
    raw = json.loads(DETECTOR_PARAMS_PATH.read_text(encoding="utf-8"))
    return {
        "window": int(raw["window"]),
        "k": float(raw["k"]),
        "consec": int(raw["consec"]),
        "min_channels": int(raw["min_channels"]),
        "max_freeze": int(raw["max_freeze"]),
    }


def _metrics_dict(m: EventMetrics) -> dict:
    d = asdict(m)
    for key, val in list(d.items()):
        if isinstance(val, float) and not np.isfinite(val):
            d[key] = None
    return d


def _eval_mad(df: pd.DataFrame, eps: dict[str, float], tpl: dict) -> EventMetrics:
    params = MadParams(
        window=tpl["window"],
        k=tpl["k"],
        consec=tpl["consec"],
        min_channels=tpl["min_channels"],
        max_freeze=tpl["max_freeze"],
        eps=eps,
    )
    vals = df[list(CHANNELS)].to_numpy(dtype=np.float64)
    alarm = run_detector(vals, CHANNELS, params) == 2
    label = df["label"].to_numpy(dtype=bool)
    return score_events(alarm, label, df.index, tol=TOL)


def _sweep_threshold_curve(
    proba: np.ndarray,
    label: np.ndarray,
    index: pd.DatetimeIndex,
    consec: int,
    thresholds: np.ndarray,
) -> list[dict]:
    curve: list[dict] = []
    for thr in thresholds:
        alarm = apply_consecutive_alarm(proba >= float(thr), consec=consec)
        m = score_events(alarm, label, index, tol=TOL)
        curve.append(
            {
                "threshold": float(thr),
                "recall": float(m.recall),
                "precision": None if not np.isfinite(m.precision) else float(m.precision),
                "false_alarms": int(m.false_alarms),
                "false_alarms_per_hour": None
                if not np.isfinite(m.false_alarms_per_hour)
                else float(m.false_alarms_per_hour),
            }
        )
    return curve


def _plot_results(results: dict, out_path: Path) -> None:
    _apply_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.22)
    ax_rec = fig.add_subplot(gs[0, 0])
    ax_fa = fig.add_subplot(gs[0, 1])
    ax_thr = fig.add_subplot(gs[1, 0])
    ax_pr = fig.add_subplot(gs[1, 1])

    splits = results["splits"]
    split_keys = ["main_2017_2018_to_2019", "cross_2018_2019_to_2017"]
    labels = [
        "GECCO 2019\n(обуч. 2017+2018)",
        "GECCO 2017\n(обуч. 2018+2019)",
    ]
    x = np.arange(len(split_keys))
    w = 0.34

    mad_rec = [splits[k]["mad"]["recall"] * 100.0 for k in split_keys]
    lgb_rec = [splits[k]["lgbm"]["recall"] * 100.0 for k in split_keys]
    mad_fa = [splits[k]["mad"]["false_alarms_per_hour"] for k in split_keys]
    lgb_fa = [splits[k]["lgbm"]["false_alarms_per_hour"] for k in split_keys]
    mad_lat = [splits[k]["mad"]["median_latency_samples"] for k in split_keys]
    lgb_lat = [splits[k]["lgbm"]["median_latency_samples"] for k in split_keys]

    # 1. Recall (%)
    _clean_ax(ax_rec)
    b1 = ax_rec.bar(x - w / 2, mad_rec, width=w, color=C_ORANGE, edgecolor="#222", label="MAD (k=6, consec=5)")
    b2 = ax_rec.bar(x + w / 2, lgb_rec, width=w, color=C_BLUE, edgecolor="#222", label="LightGBM (норм. признаки)")
    ax_rec.set_xticks(x, labels)
    ax_rec.set_ylim(0, 108)
    ax_rec.set_ylabel("Полнота по событиям (Recall), %")
    ax_rec.set_title("Полнота обнаружения событий и медианная задержка")
    for bar, val, lat in zip(b1, mad_rec, mad_lat):
        ax_rec.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.0,
            f"{val:.1f}%\n(задерж. {lat:.0f}м)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    for bar, val, lat in zip(b2, lgb_rec, lgb_lat):
        ax_rec.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.0,
            f"{val:.1f}%\n(задерж. {lat:.0f}м)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax_rec.legend(loc="upper right", frameon=True, framealpha=0.92)

    # 2. FA/час
    _clean_ax(ax_fa)
    b3 = ax_fa.bar(x - w / 2, mad_fa, width=w, color=C_ORANGE, edgecolor="#222", label="MAD (k=6, consec=5)")
    b4 = ax_fa.bar(x + w / 2, lgb_fa, width=w, color=C_BLUE, edgecolor="#222", label="LightGBM (порог с train)")
    ax_fa.axhline(0.05, color=C_RED, linestyle=":", linewidth=2.0, label="Целевой лимит ≤ 0.05 / час")
    ax_fa.set_xticks(x, labels)
    ax_fa.set_ylim(0, max(max(mad_fa), max(lgb_fa), 0.05) * 1.38)
    ax_fa.set_ylabel("Ложные тревоги в час (FA/час)")
    ax_fa.set_title("Частота ложных тревог на тесте")
    for bar, val in zip(b3, mad_fa):
        ax_fa.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.0022,
            f"{val:.4f}/ч",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    for bar, val in zip(b4, lgb_fa):
        ax_fa.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.0022,
            f"{val:.4f}/ч",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax_fa.legend(loc="upper right", frameon=True, framealpha=0.92)

    # 3. Кривая компромисса Recall vs FA/час по порогу вероятности (рабочая область p >= 0.50)
    _clean_ax(ax_thr)
    cfg = {
        "main_2017_2018_to_2019": ("LightGBM → GECCO 2019", "MAD → GECCO 2019", C_BLUE, "-", (1.45, -10.0)),
        "cross_2018_2019_to_2017": ("LightGBM → GECCO 2017", "MAD → GECCO 2017", C_GREEN, "--", (0.55, 11.0)),
    }
    for k in split_keys:
        lgb_label, mad_label, col, ls, (dx_mul, dy) = cfg[k]
        curve = [
            p
            for p in splits[k]["threshold_curve"]
            if p["threshold"] >= 0.50 and p["false_alarms_per_hour"] is not None and p["false_alarms_per_hour"] > 0
        ]
        curve.sort(key=lambda r: -r["threshold"])
        ax_thr.plot(
            [r["false_alarms_per_hour"] for r in curve],
            [r["recall"] * 100.0 for r in curve],
            linestyle=ls,
            linewidth=2.3,
            color=col,
            label=lgb_label,
        )
        sel = splits[k]["lgbm"]
        thr_sel = splits[k]["threshold"]
        ax_thr.scatter([sel["false_alarms_per_hour"]], [sel["recall"] * 100.0], s=210, marker="*", color=col, edgecolor="#111", zorder=6)
        ax_thr.annotate(
            f"p≥{thr_sel:.2f}",
            xy=(sel["false_alarms_per_hour"], sel["recall"] * 100.0),
            xytext=(sel["false_alarms_per_hour"] * dx_mul, sel["recall"] * 100.0 + dy),
            fontsize=10.5,
            fontweight="bold",
            color=col,
            arrowprops=dict(arrowstyle="->", color=col, lw=1.2),
        )
        mad_pt = splits[k]["mad"]
        ax_thr.scatter([mad_pt["false_alarms_per_hour"]], [mad_pt["recall"] * 100.0], s=110, marker="s", color=col, edgecolor="#111", zorder=5, label=mad_label)

    ax_thr.axvline(0.05, color=C_RED, linestyle=":", linewidth=2.0, label="Лимит FA ≤ 0.05 / час")
    ax_thr.set_xscale("log")
    ax_thr.set_xlim(0.001, 0.8)
    ax_thr.set_ylim(20, 102)
    ax_thr.set_xlabel("Ложные тревоги в час (лог. шкала)")
    ax_thr.set_ylabel("Recall по событиям, %")
    ax_thr.set_title("Пороговая кривая: Recall vs FA/час (p ≥ 0.50)")
    ax_thr.legend(loc="lower right", fontsize=9.8, frameon=True, framealpha=0.92, ncol=2)

    # 4. Событийная PR-кривая (Precision vs Recall при переборе порога p >= 0.50)
    _clean_ax(ax_pr)
    for k in split_keys:
        lgb_label, mad_label, col, ls, _ = cfg[k]
        curve = [p for p in splits[k]["threshold_curve"] if p["threshold"] >= 0.50 and p["precision"] is not None]
        curve.sort(key=lambda r: -r["threshold"])
        ax_pr.plot(
            [r["recall"] * 100.0 for r in curve],
            [r["precision"] * 100.0 for r in curve],
            linestyle=ls,
            linewidth=2.3,
            color=col,
            label=lgb_label,
        )
        sel = splits[k]["lgbm"]
        ax_pr.scatter([sel["recall"] * 100.0], [sel["precision"] * 100.0], s=210, marker="*", color=col, edgecolor="#111", zorder=6)
        mad_pt = splits[k]["mad"]
        ax_pr.scatter([mad_pt["recall"] * 100.0], [mad_pt["precision"] * 100.0], s=110, marker="s", color=col, edgecolor="#111", zorder=5, label=mad_label)

    ax_pr.set_xlim(25, 96)
    ax_pr.set_ylim(0, 102)
    ax_pr.set_xlabel("Полнота по событиям (Recall), %")
    ax_pr.set_ylabel("Точность по тревогам (Precision), %")
    ax_pr.set_title("Событийная PR-кривая (★ — выбранный порог, ■ — MAD)")
    ax_pr.legend(loc="upper right", fontsize=10, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Обучаемый детектор EventDetectorLGBM на нормированных признаках против MAD (GECCO)",
        y=0.975,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.08)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def main() -> None:
    EXPORTS.mkdir(parents=True, exist_ok=True)
    DEFENSE.mkdir(parents=True, exist_ok=True)
    mad_tpl = _load_mad_template()

    datasets: dict[str, dict] = {}
    for name in ("gecco2017", "gecco2018", "gecco2019"):
        df = load_dataset(name, EXTERNAL)
        eps = noise_eps(df, CHANNELS, window=mad_tpl["window"])
        X = build_event_features(df, eps=eps, channels=CHANNELS, window=mad_tpl["window"])
        y = df["label"].to_numpy(dtype=bool)
        mad_metrics = _eval_mad(df, eps, mad_tpl)
        datasets[name] = {
            "df": df,
            "eps": {k: float(v) for k, v in eps.items()},
            "X": X,
            "y": y,
            "mad": mad_metrics,
        }

    thresholds_grid = np.round(np.linspace(0.10, 0.98, 45), 4)
    split_results: dict[str, dict] = {}

    for split_key, train_names, test_name in SPLITS:
        X_train = pd.concat([datasets[n]["X"] for n in train_names], axis=0)
        y_train = np.concatenate([datasets[n]["y"] for n in train_names])
        groups = np.concatenate([np.full(len(datasets[n]["df"]), n, dtype=object) for n in train_names])

        detector = EventDetectorLGBM(
            channels=CHANNELS,
            window=mad_tpl["window"],
            consec=2,
            max_fa_per_hour=0.05,
            tol=TOL,
            n_folds=4,
            augment_channels=True,
            random_state=42,
            n_jobs=1,
        )
        detector.fit(X_train, y_train, groups=groups, index=X_train.index)

        test_entry = datasets[test_name]
        df_test = test_entry["df"]
        X_test = test_entry["X"]
        y_test = test_entry["y"]

        proba_test = detector.predict_proba(X_test)
        alarm_test = apply_consecutive_alarm(proba_test >= detector.threshold_, consec=detector.consec)
        lgbm_metrics = score_events(alarm_test, y_test, df_test.index, tol=TOL)
        curve = _sweep_threshold_curve(proba_test, y_test, df_test.index, detector.consec, thresholds_grid)

        top_feats = [
            {"feature": fname, "importance": float(imp)}
            for fname, imp in detector.top_features(15)
        ]

        split_results[split_key] = {
            "train_datasets": list(train_names),
            "test_dataset": test_name,
            "threshold": float(detector.threshold_),
            "consec": int(detector.consec),
            "oof_train_summary": detector.oof_metrics_,
            "test_eps": test_entry["eps"],
            "mad": _metrics_dict(test_entry["mad"]),
            "lgbm": _metrics_dict(lgbm_metrics),
            "top_features": top_feats,
            "threshold_curve": curve,
        }

        print(
            f"[{split_key}] thr={detector.threshold_:.4f} (consec={detector.consec}) | "
            f"MAD: rec={test_entry['mad'].recall:.3f}, prec={test_entry['mad'].precision:.3f}, "
            f"FA/h={test_entry['mad'].false_alarms_per_hour:.4f}, "
            f"med={test_entry['mad'].median_latency_samples}, p90={test_entry['mad'].p90_latency_samples} | "
            f"LGBM: rec={lgbm_metrics.recall:.3f}, prec={lgbm_metrics.precision:.3f}, "
            f"FA/h={lgbm_metrics.false_alarms_per_hour:.4f}, "
            f"med={lgbm_metrics.median_latency_samples}, p90={lgbm_metrics.p90_latency_samples}"
        )

    payload = {
        "model": "EventDetectorLGBM",
        "channels": list(CHANNELS),
        "n_features": len(EVENT_FEATURE_NAMES),
        "features": list(EVENT_FEATURE_NAMES),
        "mad_params": mad_tpl,
        "tol_samples": TOL,
        "splits": split_results,
    }
    JSON_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _plot_results(payload, PNG_OUT)
    print(f"Saved {JSON_OUT} and {PNG_OUT}")


if __name__ == "__main__":
    main()
