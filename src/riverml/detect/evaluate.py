"""Событийная оценка детектора и подбор параметров.

Метрики считаются по событиям, а не по точкам: для раннего оповещения важно
«поймали ли сброс и насколько быстро», а не доля размеченных минут.
"""
from __future__ import annotations

import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from riverml.detect.mad import MAD_TO_SIGMA, MadParams, run_detector
from riverml.schemas import DetectorParams


def segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Непрерывные True-участки как [start, end] включительно."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


@dataclass
class EventMetrics:
    n_events: int
    detected: int
    recall: float
    precision: float
    false_alarms: int
    false_alarms_per_hour: float
    median_latency_samples: float | None
    p90_latency_samples: float | None


def score_events(alarm: np.ndarray, label: np.ndarray, index: pd.DatetimeIndex, tol: int = 10) -> EventMetrics:
    """alarm/label — bool по замерам. tol — замеров допуска вокруг события."""
    events = segments(label)
    onsets = np.flatnonzero(np.diff(np.concatenate([[0], alarm.astype(np.int8)])) == 1)

    covered = np.zeros(len(label), dtype=bool)
    latencies, detected = [], 0
    for s, e in events:
        lo, hi = max(0, s - tol), min(len(label) - 1, e + tol)
        covered[lo : hi + 1] = True
        hits = np.flatnonzero(alarm[s : hi + 1])
        if hits.size:
            detected += 1
            latencies.append(int(hits[0]))

    false = int((~covered[onsets]).sum()) if onsets.size else 0
    true_onsets = int(onsets.size - false)

    normal = ~covered
    hours = float("nan")
    if normal.any() and len(index) > 1:
        dt = pd.Series(index).diff().median()
        if pd.notna(dt):
            step_s = dt.total_seconds()
            if step_s > 0:
                hours = float(normal.sum()) * (step_s / 3600.0)

    return EventMetrics(
        n_events=len(events),
        detected=detected,
        recall=detected / len(events) if events else float("nan"),
        precision=true_onsets / onsets.size if onsets.size else float("nan"),
        false_alarms=false,
        false_alarms_per_hour=false / hours if hours and hours == hours else float("nan"),
        median_latency_samples=float(np.median(latencies)) if latencies else None,
        p90_latency_samples=float(np.percentile(latencies, 90)) if latencies else None,
    )


def noise_eps(df: pd.DataFrame, channels: tuple[str, ...], window: int = 30) -> dict[str, float]:
    """eps = max(1.4826 * median(rolling(window).MAD вне событий), квант).

    Нужен для чужих датасетов: единицы и уровень шума у них другие,
    фиксированный eps из configs/ под наши датчики заглушил бы канал.

    Данные часто квантованы (pH 8.36 → 8.35): медиана разностей = 0, и eps≈0
    давал бы тревогу на каждый шаг квантования. Поэтому берём скользящий MAD
    и ограничиваем снизу 5-м перцентилем ненулевых последовательных разностей.
    """
    if window < 1:
        raise ValueError(f"некорректное окно: {window}")
    normal = df.loc[~df["label"]]
    out = {}
    for ch in channels:
        d = normal[ch].diff().abs().dropna()
        if d.empty:
            raise ValueError(f"канал {ch}: нет данных для оценки шума")
        nz = d[d > 0]
        if nz.empty:  # константный канал — сигнала нет, детектировать нечего
            continue
        vals = normal[ch].dropna().to_numpy(dtype=np.float64)
        if vals.size >= window:
            w = np.lib.stride_tricks.sliding_window_view(vals, window)
            med = np.median(w, axis=1, keepdims=True)
            mad = np.median(np.abs(w - med), axis=1)
            med_mad = float(np.median(mad))
        else:
            med = float(np.median(vals))
            med_mad = float(np.median(np.abs(vals - med)))
        sigma = MAD_TO_SIGMA * med_mad
        out[ch] = max(sigma, float(nz.quantile(0.05)))
    return out


def _eval_one(p: MadParams, data: tuple) -> dict:
    vals, channels, label, index = data
    alarm = run_detector(vals, channels, p) == 2
    return {
        "k": p.k,
        "consec": p.consec,
        "max_freeze": p.max_freeze,
        **asdict(score_events(alarm, label, index)),
    }


def tune(
    df: pd.DataFrame,
    channels: tuple[str, ...],
    base: MadParams,
    ks: tuple[float, ...] = (2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0),
    consecs: tuple[int, ...] = (1, 2, 3, 5),
    max_freezes: tuple[int, ...] = (30, 60, 120),
    max_fa_per_hour: float = 0.05,
) -> tuple[pd.DataFrame, MadParams]:
    """Сетка k × consec × max_freeze. Выбор: макс. recall при FA/час ≤ порога, при равенстве — меньше задержка."""
    vals = df[list(channels)].to_numpy(dtype=np.float64)
    label = df["label"].to_numpy(dtype=bool)
    configs = [
        replace(base, k=k, consec=c, max_freeze=mf)
        for k, c, mf in itertools.product(ks, consecs, max_freezes)
    ]
    workers = min(len(configs), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_eval_one, configs, itertools.repeat((vals, channels, label, df.index))))
    grid = pd.DataFrame(results)

    ok = grid[grid.false_alarms_per_hour <= max_fa_per_hour]
    pool = ok if not ok.empty else grid.nsmallest(3, "false_alarms_per_hour")
    best = pool.sort_values(
        ["recall", "false_alarms_per_hour", "median_latency_samples"], ascending=[False, True, True]
    ).iloc[0]
    return grid, replace(base, k=float(best.k), consec=int(best.consec), max_freeze=int(best.max_freeze))


def export(grid: pd.DataFrame, best: MadParams, dataset: str, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out / f"tune_grid_{dataset}.csv", index=False)
    mask = (grid.k == best.k) & (grid.consec == best.consec)
    if "max_freeze" in grid.columns:
        mask = mask & (grid.max_freeze == best.max_freeze)
    row = grid[mask].iloc[0]
    params = DetectorParams(
        window=best.window, k=best.k, consec=best.consec, min_channels=best.min_channels,
        max_freeze=best.max_freeze, eps=dict(best.eps), tuned_on=dataset,
        false_alarms_per_hour=float(row.false_alarms_per_hour),
        median_latency_samples=None if pd.isna(row.median_latency_samples) else float(row.median_latency_samples),
        event_recall=float(row.recall),
    )
    p = out / "detector_params.json"
    p.write_text(json.dumps(params.model_dump(), ensure_ascii=False, indent=2))
    _plot(grid, out / f"tune_{dataset}.png")
    return p


def _plot(grid: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    group_cols = ["consec", "max_freeze"] if "max_freeze" in grid.columns else ["consec"]
    for key, g in grid.groupby(group_cols):
        g = g.sort_values("k")
        label = f"consec={key[0]}, max_freeze={key[1]}" if isinstance(key, tuple) else f"consec={key}"
        ax.plot(g.false_alarms_per_hour, g.recall, marker="o", label=label, alpha=0.85)
        for _, r in g.iterrows():
            ax.annotate(f"k={r.k:g}", (r.false_alarms_per_hour, r.recall), fontsize=6.5, alpha=0.65)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("ложные тревоги в час")
    ax.set_ylabel("доля пойманных событий")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
