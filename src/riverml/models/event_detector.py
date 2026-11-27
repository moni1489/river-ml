"""Обучаемый событийный детектор аномалий («событие / норма») по датчикам GECCO.

Строит строго причинные и строго безразмерные (нормированные) признаки окна по
каналам ``CHANNELS = ("ph", "ec", "t_water", "turb")``, чтобы модель переносилась
между датасетами с разными единицами измерения (например, мкСм/см и мСм/см).

Модель ``EventDetectorLGBM`` оборачивает ``lightgbm.LGBMClassifier`` и подбирает
порог вероятности строго на обучающих данных через хронологическую out-of-fold
валидацию с максимизацией событийного ``recall`` при ограничении ``FA/час <= 0.05``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from numpy.lib.stride_tricks import sliding_window_view

from riverml.datasets.load import CHANNELS
from riverml.detect.evaluate import EventMetrics, score_events
from riverml.detect.mad import MAD_TO_SIGMA

PER_CHANNEL_SUFFIXES: tuple[str, ...] = (
    "signed_z",
    "abs_z",
    "delta_z_5m",
    "slope_z_5m",
    "delta_z_15m",
    "slope_z_15m",
    "rel_std_5m",
    "rel_std_15m",
    "min_abs_z_3m",
    "min_abs_z_5m",
    "mean_abs_z_5m",
)

CROSS_CHANNEL_FEATURES: tuple[str, ...] = (
    "max_abs_z",
    "second_abs_z",
    "sum_abs_z",
    "n_channels_z_gt_3",
    "n_channels_z_gt_6",
    "max_min_abs_z_3m",
    "max_min_abs_z_5m",
    "max_mean_abs_z_5m",
    "max_abs_delta_5m",
    "max_abs_delta_15m",
    "max_abs_slope_5m",
    "max_abs_slope_15m",
    "max_rel_std_5m",
    "max_rel_std_15m",
)

EVENT_FEATURE_NAMES: tuple[str, ...] = (
    *(f"{ch}_{suf}" for ch in CHANNELS for suf in PER_CHANNEL_SUFFIXES),
    *CROSS_CHANNEL_FEATURES,
)


def _causal_rolling_med_mad(
    s: pd.Series,
    window: int = 30,
    min_periods: int | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Причинная скользящая медиана и MAD строго по прошлым точкам ``[t-window, t-1]``."""
    if window < 2:
        raise ValueError(f"window должен быть >= 2, получено {window}")
    mp = max(5, window // 2) if min_periods is None else int(min_periods)
    mp = min(mp, window)

    if s.empty:
        empty = pd.Series(dtype=np.float64, index=s.index)
        return empty, empty.copy()

    past = s.shift(1)
    med = past.rolling(window, min_periods=mp).median()

    arr = past.to_numpy(dtype=np.float64)
    padded = np.concatenate([np.full(window - 1, np.nan, dtype=np.float64), arr])
    win = sliding_window_view(padded, window)
    med_arr = med.to_numpy(dtype=np.float64)

    diff = np.abs(win - med_arr[:, None])
    has_nan = np.isnan(diff).any(axis=1)
    mad_arr = np.full(len(arr), np.nan, dtype=np.float64)

    clean = ~has_nan
    if clean.any():
        mad_arr[clean] = np.median(diff[clean], axis=1)
    if has_nan.any():
        valid_cnt = np.sum(~np.isnan(diff[has_nan]), axis=1)
        sub = np.full(int(has_nan.sum()), np.nan, dtype=np.float64)
        ok = valid_cnt >= mp
        if ok.any():
            sub[ok] = np.nanmedian(diff[has_nan][ok], axis=1)
        mad_arr[has_nan] = sub

    return med, pd.Series(mad_arr, index=s.index, dtype=np.float64)


def _causal_rolling_slope(s: pd.Series, window: int) -> pd.Series:
    """Причинный линейный наклон OLS (единиц/шаг) по окну ``[t-window+1, t]``."""
    if window < 2:
        raise ValueError(f"window наклона должен быть >= 2, получено {window}")
    if s.empty:
        return pd.Series(dtype=np.float64, index=s.index)

    arr = s.to_numpy(dtype=np.float64)
    padded = np.concatenate([np.full(window - 1, np.nan, dtype=np.float64), arr])
    win = sliding_window_view(padded, window)
    t = np.arange(window, dtype=np.float64)
    t_centered = t - t.mean()
    weights = t_centered / float(np.sum(t_centered * t_centered))
    slope = win @ weights
    return pd.Series(slope, index=s.index, dtype=np.float64)


def _causal_scale_eps(s: pd.Series, mad: pd.Series) -> pd.Series:
    """Причинный и масштабно-инвариантный пол знаменателя, если ``eps`` не задан."""
    if s.empty:
        return pd.Series(dtype=np.float64, index=s.index)
    abs_diff = s.diff().abs()
    nz = abs_diff.where(abs_diff > 0.0)
    nz_floor = nz.expanding(min_periods=1).min().ffill().fillna(0.0)
    sigma_floor = (MAD_TO_SIGMA * mad).expanding(min_periods=1).median().fillna(0.0)
    eps_s = np.maximum(sigma_floor, nz_floor)
    # Если ряд абсолютно константен (разности и MAD равны нулю), защищаем от деления на 0
    return eps_s.where(eps_s > 0.0, 1e-12)


def build_event_features(
    df: pd.DataFrame,
    eps: Mapping[str, float] | None = None,
    *,
    channels: tuple[str, ...] = CHANNELS,
    window: int = 30,
    short_win: int = 5,
    long_win: int = 15,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Строит строго причинные безразмерные признаки окна по каналам ``channels``.

    Все признаки нормируются на причинный робастный масштаб
    ``denom = 1.4826 * MAD(t-window..t-1) + eps[ch]`` и потому инвариантны к
    масштабу единиц (мкСм/см vs мСм/см) и сдвигу базового уровня.
    """
    if short_win < 2 or long_win < 2:
        raise ValueError("short_win и long_win должны быть >= 2")

    feats = pd.DataFrame(index=df.index)
    abs_zs: list[pd.Series] = []
    min3s: list[pd.Series] = []
    min5s: list[pd.Series] = []
    mean5s: list[pd.Series] = []
    d5s: list[pd.Series] = []
    d15s: list[pd.Series] = []
    sl5s: list[pd.Series] = []
    sl15s: list[pd.Series] = []
    std5s: list[pd.Series] = []
    std15s: list[pd.Series] = []

    mp_std_short = min(3, short_win)
    mp_std_long = min(5, long_win)

    for ch in channels:
        if ch in df.columns:
            s = pd.to_numeric(df[ch], errors="coerce").astype(np.float64)
        else:
            s = pd.Series(np.nan, index=df.index, dtype=np.float64)

        med, mad = _causal_rolling_med_mad(s, window=window, min_periods=min_periods)
        if eps is not None and ch in eps:
            eps_val: float | pd.Series = float(eps[ch])
        else:
            eps_val = _causal_scale_eps(s, mad)
        denom = MAD_TO_SIGMA * mad + eps_val

        signed_z = (s - med) / denom
        abs_z = signed_z.abs()
        delta_5m = (s - s.shift(short_win)) / denom
        slope_5m = _causal_rolling_slope(s, short_win) / denom
        delta_15m = (s - s.shift(long_win)) / denom
        slope_15m = _causal_rolling_slope(s, long_win) / denom
        rel_std_5m = s.rolling(short_win, min_periods=mp_std_short).std() / denom
        rel_std_15m = s.rolling(long_win, min_periods=mp_std_long).std() / denom

        min_3m = abs_z.rolling(3, min_periods=3).min()
        min_5m = abs_z.rolling(short_win, min_periods=short_win).min()
        mean_5m = abs_z.rolling(short_win, min_periods=mp_std_short).mean()

        feats[f"{ch}_signed_z"] = signed_z
        feats[f"{ch}_abs_z"] = abs_z
        feats[f"{ch}_delta_z_5m"] = delta_5m
        feats[f"{ch}_slope_z_5m"] = slope_5m
        feats[f"{ch}_delta_z_15m"] = delta_15m
        feats[f"{ch}_slope_z_15m"] = slope_15m
        feats[f"{ch}_rel_std_5m"] = rel_std_5m
        feats[f"{ch}_rel_std_15m"] = rel_std_15m
        feats[f"{ch}_min_abs_z_3m"] = min_3m
        feats[f"{ch}_min_abs_z_5m"] = min_5m
        feats[f"{ch}_mean_abs_z_5m"] = mean_5m

        abs_zs.append(abs_z)
        min3s.append(min_3m)
        min5s.append(min_5m)
        mean5s.append(mean_5m)
        d5s.append(delta_5m.abs())
        d15s.append(delta_15m.abs())
        sl5s.append(slope_5m.abs())
        sl15s.append(slope_15m.abs())
        std5s.append(rel_std_5m)
        std15s.append(rel_std_15m)

    az_df = pd.concat(abs_zs, axis=1)
    az_arr = az_df.to_numpy(dtype=np.float64)
    # Для сортировки по величине отклонения заменяем NaN на -inf, чтобы не терять валидные каналы
    az_sortable = np.where(np.isnan(az_arr), -np.inf, az_arr)
    sorted_z = np.sort(az_sortable, axis=1)[:, ::-1]
    top1 = np.where(np.isfinite(sorted_z[:, 0]), sorted_z[:, 0], np.nan)
    top2 = np.where(np.isfinite(sorted_z[:, 1]), sorted_z[:, 1], np.nan) if sorted_z.shape[1] > 1 else np.nan

    feats["max_abs_z"] = top1
    feats["second_abs_z"] = top2
    feats["sum_abs_z"] = az_df.sum(axis=1, min_count=1)
    feats["n_channels_z_gt_3"] = (az_df > 3.0).sum(axis=1).astype(np.float64)
    feats["n_channels_z_gt_6"] = (az_df > 6.0).sum(axis=1).astype(np.float64)
    feats["max_min_abs_z_3m"] = pd.concat(min3s, axis=1).max(axis=1)
    feats["max_min_abs_z_5m"] = pd.concat(min5s, axis=1).max(axis=1)
    feats["max_mean_abs_z_5m"] = pd.concat(mean5s, axis=1).max(axis=1)
    feats["max_abs_delta_5m"] = pd.concat(d5s, axis=1).max(axis=1)
    feats["max_abs_delta_15m"] = pd.concat(d15s, axis=1).max(axis=1)
    feats["max_abs_slope_5m"] = pd.concat(sl5s, axis=1).max(axis=1)
    feats["max_abs_slope_15m"] = pd.concat(sl15s, axis=1).max(axis=1)
    feats["max_rel_std_5m"] = pd.concat(std5s, axis=1).max(axis=1)
    feats["max_rel_std_15m"] = pd.concat(std15s, axis=1).max(axis=1)
    return feats


def apply_consecutive_alarm(mask: np.ndarray, consec: int = 2) -> np.ndarray:
    """Возвращает True в точке ``t``, если ``mask[t-consec+1 .. t]`` все True (причинно)."""
    arr = np.asarray(mask, dtype=bool)
    if consec <= 1 or arr.size == 0:
        return arr.copy()
    if arr.size < consec:
        return np.zeros_like(arr, dtype=bool)
    padded = np.concatenate([np.zeros(consec - 1, dtype=bool), arr])
    return sliding_window_view(padded, consec).all(axis=1)


def _augment_cyclic_channels(
    X: pd.DataFrame,
    y: np.ndarray,
    channels: tuple[str, ...] = CHANNELS,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Циклически переставляет канальные признаки, чтобы модель не запоминала конкретный канал."""
    expected = [f"{ch}_{suf}" for ch in channels for suf in PER_CHANNEL_SUFFIXES]
    if not all(col in X.columns for col in expected):
        return X, y

    frames: list[pd.DataFrame] = []
    ys: list[np.ndarray] = []
    n_ch = len(channels)
    for shift in range(n_ch):
        if shift == 0:
            frames.append(X)
        else:
            Xc = X.copy()
            for idx_c, dst in enumerate(channels):
                src = channels[(idx_c + shift) % n_ch]
                for suf in PER_CHANNEL_SUFFIXES:
                    Xc[f"{dst}_{suf}"] = X[f"{src}_{suf}"].to_numpy()
            frames.append(Xc)
        ys.append(y)
    return pd.concat(frames, axis=0, ignore_index=True), np.concatenate(ys)


@dataclass
class EventDetectorLGBM:
    """Обучаемый событийный детектор «событие / норма» на LightGBM."""

    channels: tuple[str, ...] = CHANNELS
    window: int = 30
    short_win: int = 5
    long_win: int = 15
    min_periods: int | None = None
    consec: int = 2
    max_fa_per_hour: float = 0.05
    tol: int = 10
    n_folds: int = 4
    augment_channels: bool = True
    n_estimators: int = 150
    learning_rate: float = 0.05
    num_leaves: int = 15
    min_child_samples: int = 50
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    class_weight: str | dict[Any, float] | None = "balanced"
    random_state: int = 42
    n_jobs: int = 1

    model_: LGBMClassifier | None = field(default=None, init=False)
    threshold_: float = field(default=0.5, init=False)
    feature_names_: list[str] = field(default_factory=list, init=False)
    feature_importances_: dict[str, float] = field(default_factory=dict, init=False)
    oof_metrics_: dict[str, Any] = field(default_factory=dict, init=False)

    def _make_classifier(self) -> LGBMClassifier:
        return LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            class_weight=self.class_weight,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=-1,
        )

    def _fit_clf(self, X: pd.DataFrame, y: np.ndarray) -> LGBMClassifier:
        if self.augment_channels:
            X_fit, y_fit = _augment_cyclic_channels(X, y, self.channels)
        else:
            X_fit, y_fit = X, y
        clf = self._make_classifier()
        clf.fit(X_fit, y_fit)
        return clf

    def _tune_threshold_oof(
        self,
        oof_probs: np.ndarray,
        y: np.ndarray,
        idx: pd.DatetimeIndex,
        group_arr: np.ndarray,
        unique_groups: list[Any],
    ) -> tuple[float, dict[str, Any]]:
        grid = np.round(np.linspace(0.05, 0.98, 94), 4)
        best_thr = 0.5
        best_key: tuple[int, float, float, float] = (-1, -1.0, -1e9, -1e9)
        best_info: dict[str, Any] = {}

        for thr in grid:
            group_metrics: list[EventMetrics] = []
            det_sum = 0
            ev_sum = 0
            fas: list[float] = []
            latencies: list[float] = []

            for grp in unique_groups:
                g_mask = group_arr == grp
                alarm_g = apply_consecutive_alarm(oof_probs[g_mask] >= float(thr), consec=self.consec)
                m_g = score_events(alarm_g, y[g_mask], idx[g_mask], tol=self.tol)
                group_metrics.append(m_g)
                det_sum += m_g.detected
                ev_sum += m_g.n_events
                if np.isfinite(m_g.false_alarms_per_hour):
                    fas.append(float(m_g.false_alarms_per_hour))
                if m_g.median_latency_samples is not None:
                    latencies.append(float(m_g.median_latency_samples))

            if ev_sum == 0 or not fas:
                continue

            rec = det_sum / ev_sum
            max_fa = max(fas)
            mean_fa = float(np.mean(fas))
            mean_lat = float(np.mean(latencies)) if latencies else 0.0
            feasible = int(max_fa <= self.max_fa_per_hour)
            key = (feasible, rec, -mean_fa, -mean_lat) if feasible else (0, -max_fa, rec, -mean_lat)

            if key > best_key:
                best_key = key
                best_thr = float(thr)
                best_info = {
                    "threshold": best_thr,
                    "oof_recall": float(rec),
                    "oof_max_fa_per_hour": float(max_fa),
                    "oof_mean_fa_per_hour": float(mean_fa),
                    "oof_detected": int(det_sum),
                    "oof_n_events": int(ev_sum),
                    "feasible": bool(feasible),
                }

        if not best_info:
            best_info = {"threshold": 0.5, "feasible": False, "note": "fallback_no_events_or_dt"}
        return best_thr, best_info

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        *,
        groups: Sequence[Any] | np.ndarray | None = None,
        index: pd.DatetimeIndex | None = None,
    ) -> EventDetectorLGBM:
        """Обучает LightGBM и подбирает порог вероятности строго по OOF на train."""
        if len(X) != len(y):
            raise ValueError(f"несовпадение длин X ({len(X)}) и y ({len(y)})")
        if len(X) == 0:
            raise ValueError("передан пустой обучающий набор")

        idx = index if index is not None else X.index
        if not isinstance(idx, pd.DatetimeIndex):
            raise TypeError("для событийного подбора порога требуется DatetimeIndex в X или index")

        y_arr = np.asarray(y, dtype=bool)
        if np.unique(y_arr).size < 2:
            raise ValueError("в обучающей выборке должны присутствовать оба класса (True и False)")

        cols = list(X.columns)
        X_num = X.reset_index(drop=True)

        if groups is None:
            group_arr = np.zeros(len(X_num), dtype=object)
            unique_groups: list[Any] = [0]
        else:
            if len(groups) != len(X_num):
                raise ValueError(f"несовпадение длин groups ({len(groups)}) и X ({len(X_num)})")
            group_arr = np.asarray(groups, dtype=object)
            unique_groups = list(dict.fromkeys(group_arr.tolist()))

        # Хронологические фолды внутри каждой группы (года/сессии) без перемешивания
        blocks_by_group: dict[Any, list[np.ndarray]] = {}
        n_folds_eff = max(2, int(self.n_folds))
        for grp in unique_groups:
            pos = np.flatnonzero(group_arr == grp)
            k_eff = min(n_folds_eff, len(pos))
            blocks_by_group[grp] = [np.asarray(b, dtype=np.int64) for b in np.array_split(pos, k_eff) if len(b) > 0]

        max_folds = max(len(bs) for bs in blocks_by_group.values())
        oof_probs = np.zeros(len(X_num), dtype=np.float64)

        for fold_idx in range(max_folds):
            val_parts = [bs[fold_idx] for bs in blocks_by_group.values() if fold_idx < len(bs)]
            if not val_parts:
                continue
            val_idx = np.concatenate(val_parts)
            tr_mask = np.ones(len(X_num), dtype=bool)
            tr_mask[val_idx] = False

            y_tr = y_arr[tr_mask]
            if np.unique(y_tr).size >= 2 and tr_mask.any():
                fold_clf = self._fit_clf(X_num.iloc[tr_mask], y_tr)
                oof_probs[val_idx] = fold_clf.predict_proba(X_num.iloc[val_idx])[:, 1]
            else:
                # Вырожденный срез без одного из классов — безопасный фолбэк
                oof_probs[val_idx] = 0.0

        thr, oof_info = self._tune_threshold_oof(oof_probs, y_arr, idx, group_arr, unique_groups)

        full_clf = self._fit_clf(X_num, y_arr)
        self.model_ = full_clf
        self.threshold_ = thr
        self.feature_names_ = cols
        self.feature_importances_ = {
            name: float(imp) for name, imp in zip(cols, full_clf.feature_importances_)
        }
        self.oof_metrics_ = oof_info
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Возвращает 1D-массив вероятностей события ``P(label == True)``."""
        if self.model_ is None:
            raise RuntimeError("модель не обучена — сначала вызовите fit()")
        X_in = X[self.feature_names_] if self.feature_names_ else X
        return np.asarray(self.model_.predict_proba(X_in)[:, 1], dtype=np.float64)

    def predict_alarm(
        self,
        df: pd.DataFrame,
        eps: Mapping[str, float] | None = None,
    ) -> np.ndarray:
        """Строит признаки по ``df`` и возвращает bool-массив тревог с порогом ``threshold_``."""
        X = build_event_features(
            df,
            eps=eps,
            channels=self.channels,
            window=self.window,
            short_win=self.short_win,
            long_win=self.long_win,
            min_periods=self.min_periods,
        )
        proba = self.predict_proba(X)
        return apply_consecutive_alarm(proba >= self.threshold_, consec=self.consec)

    def top_features(self, n: int = 15) -> list[tuple[str, float]]:
        """Возвращает топ-N признаков по важности LightGBM."""
        if not self.feature_importances_:
            raise RuntimeError("модель не обучена — важности признаков недоступны")
        return sorted(self.feature_importances_.items(), key=lambda kv: -kv[1])[:n]

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: Path | str) -> EventDetectorLGBM:
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"ожидался {cls.__name__}, получено {type(obj).__name__}")
        return obj
