"""Серверные модели ожидаемого суточного хода для pH и температуры воды.

Предназначены для снятия детерминированного суточного цикла (фотосинтез, прогрев)
перед запуском эталонного `MadDetector` на остатках ``residual = x - expected``.
Обучение выполняется строго по точкам ``label == False``, все лаги и скользящие
признаки строго причинны (только прошлые значения через ``shift(1)``).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

DEFAULT_TARGET_CHANNELS: tuple[str, ...] = ("ph", "t_water")


def _as_frames(data: pd.DataFrame | Sequence[pd.DataFrame]) -> list[pd.DataFrame]:
    if isinstance(data, pd.DataFrame):
        return [data]
    frames = list(data)
    if not frames:
        raise ValueError("передан пустой список датафреймов")
    return frames


def _validate_datetime_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("ожидается DatetimeIndex в DataFrame")
    return df.index


def _slot_index(index: pd.DatetimeIndex, slot_minutes: int) -> np.ndarray:
    minutes = index.hour * 60 + index.minute
    return (minutes // slot_minutes).to_numpy(dtype=np.int32)


def build_diurnal_features(
    df: pd.DataFrame,
    target: str,
    *,
    lags: tuple[int, ...] = (1, 2, 3, 4, 96),
    win_6h: int = 24,
    win_24h: int = 96,
) -> pd.DataFrame:
    """Формирует строго причинные признаки суточного хода для канала ``target``.

    Для ``target`` используются только прошлые значения (``shift(k)``, ``k >= 1``),
    без утечки текущего шага ``t`` и будущего. Для ``ph`` дополнительно передаётся
    текущая температура воды ``t_water`` (если присутствует в ``df``).
    """
    idx = _validate_datetime_index(df)
    if target not in df.columns:
        raise KeyError(f"канал {target!r} отсутствует в DataFrame")

    hour_f = idx.hour + idx.minute / 60.0 + idx.second / 3600.0
    doy_f = idx.day_of_year + hour_f / 24.0

    feats = pd.DataFrame(index=idx)
    feats["hour_sin"] = np.sin(2.0 * np.pi * hour_f / 24.0)
    feats["hour_cos"] = np.cos(2.0 * np.pi * hour_f / 24.0)
    feats["doy_sin"] = np.sin(2.0 * np.pi * doy_f / 365.25)
    feats["doy_cos"] = np.cos(2.0 * np.pi * doy_f / 365.25)

    s = pd.to_numeric(df[target], errors="coerce").astype(float)
    for lag in lags:
        if lag < 1:
            raise ValueError(f"лаг должен быть >= 1, получено {lag}")
        feats[f"{target}_lag_{lag}"] = s.shift(lag)

    past = s.shift(1)
    feats[f"{target}_roll_mean_6h"] = past.rolling(win_6h, min_periods=min(4, win_6h)).mean()
    feats[f"{target}_roll_std_6h"] = past.rolling(win_6h, min_periods=min(4, win_6h)).std()
    feats[f"{target}_roll_mean_24h"] = past.rolling(win_24h, min_periods=min(12, win_24h)).mean()
    feats[f"{target}_roll_std_24h"] = past.rolling(win_24h, min_periods=min(12, win_24h)).std()

    if target == "ph" and "t_water" in df.columns:
        feats["t_water"] = pd.to_numeric(df["t_water"], errors="coerce").astype(float)

    return feats


class _BaseDiurnalModel:
    channels: tuple[str, ...]

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def residuals(self, df: pd.DataFrame, *, keep_other_channels: bool = True) -> pd.DataFrame:
        """Возвращает DataFrame с остатками ``x - expected`` для целевых каналов."""
        pred = self.predict(df)
        out = df.copy() if keep_other_channels else pd.DataFrame(index=df.index)
        for ch in self.channels:
            if ch in df.columns:
                out[ch] = pd.to_numeric(df[ch], errors="coerce").astype(float) - pred[ch]
        return out


@dataclass
class SeasonalBaseline(_BaseDiurnalModel):
    """Причинный сезонно-суточный профиль по слоту суток.

    Декомпозиция ``expected(t) = recent_level(t) + diurnal_shape(slot(t))``:
    - ``recent_level(t)``: причинная медиана за последние ``level_steps`` шагов (24 ч);
    - ``diurnal_shape(slot)``: причинная медиана отклонения от ``recent_level`` по тому же
      слоту суток за прошлые ``lookback_days`` дней.
    При ``fit`` (только на ``label == False``) запоминается априорный суточный профиль
    и глобальная медиана для холодного старта (первые ``min_periods`` дней).
    """

    channels: tuple[str, ...] = DEFAULT_TARGET_CHANNELS
    slot_minutes: int = 15
    lookback_days: int = 14
    level_steps: int = 96
    min_periods: int = 2

    slot_priors_: dict[str, dict[int, float]] = field(default_factory=dict, init=False)
    global_medians_: dict[str, float] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if 1440 % self.slot_minutes != 0 or self.slot_minutes <= 0:
            raise ValueError(f"1440 должно делиться на slot_minutes={self.slot_minutes}")
        if self.lookback_days < 1 or self.level_steps < 1 or self.min_periods < 1:
            raise ValueError("lookback_days, level_steps и min_periods должны быть >= 1")

    def fit(self, data: pd.DataFrame | Sequence[pd.DataFrame]) -> SeasonalBaseline:
        """Обучает априорный профиль суточного хода строго на нормальных точках (``label == False``)."""
        frames = _as_frames(data)
        self.slot_priors_.clear()
        self.global_medians_.clear()

        for ch in self.channels:
            slot_chunks: list[pd.Series] = []
            normal_vals: list[pd.Series] = []
            for df in frames:
                idx = _validate_datetime_index(df)
                if ch not in df.columns or "label" not in df.columns:
                    continue
                s = pd.to_numeric(df[ch], errors="coerce").astype(float)
                level = s.shift(1).rolling(self.level_steps, min_periods=self.level_steps).median()
                if level.notna().any():
                    detrended = s - level
                else:
                    detrended = s - s.loc[~df["label"].astype(bool)].median()
                mask = (~df["label"].astype(bool)) & s.notna()
                if mask.any():
                    normal_vals.append(s.loc[mask])
                    det_norm = detrended.loc[mask].dropna()
                    if not det_norm.empty:
                        slots = pd.Series(_slot_index(idx, self.slot_minutes), index=idx).loc[det_norm.index]
                        slot_chunks.append(pd.DataFrame({"slot": slots, "val": det_norm}))
            if not normal_vals:
                raise ValueError(f"нет нормальных точек (label == False) для канала {ch!r}")
            self.global_medians_[ch] = float(pd.concat(normal_vals).median())
            if slot_chunks:
                cat = pd.concat(slot_chunks, ignore_index=True)
                med_by_slot = cat.groupby("slot")["val"].median()
                self.slot_priors_[ch] = {int(k): float(v) for k, v in med_by_slot.items()}
            else:
                self.slot_priors_[ch] = {}
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        idx = _validate_datetime_index(df)
        slots = _slot_index(idx, self.slot_minutes)
        out = pd.DataFrame(index=idx)

        for ch in self.channels:
            if ch not in df.columns:
                continue
            s = pd.to_numeric(df[ch], errors="coerce").astype(float)
            fallback_level = self.global_medians_.get(ch, float(s.dropna().median()) if s.notna().any() else 0.0)
            prior = self.slot_priors_.get(ch)
            prior_series = pd.Series(slots, index=idx).map(prior).fillna(0.0) if prior else pd.Series(0.0, index=idx)

            full_level = s.shift(1).rolling(self.level_steps, min_periods=self.level_steps).median()
            deseason = s - prior_series
            cold_level = deseason.shift(1).rolling(self.level_steps, min_periods=1).median().fillna(fallback_level)
            level = full_level.fillna(cold_level)
            detrended = s - level

            causal_shape = detrended.groupby(slots).transform(
                lambda g: g.shift(1).rolling(self.lookback_days, min_periods=self.min_periods).median()
            )
            shape = causal_shape.fillna(prior_series)
            out[ch] = level + shape
        return out


@dataclass
class LGBMDiurnalBaseline(_BaseDiurnalModel):
    """LightGBM-модель ожидаемого значения ``ph`` и ``t_water`` на текущий шаг.

    Обучается отдельно для каждого канала строго на точках ``label == False``.
    При передаче нескольких датафреймов признаки вычисляются независимо по каждому
    рядам (без сквозных лагов через границы серий и без случайного перемешивания).
    """

    channels: tuple[str, ...] = DEFAULT_TARGET_CHANNELS
    lags: tuple[int, ...] = (1, 2, 3, 4, 96)
    win_6h: int = 24
    win_24h: int = 96
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 20
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    random_state: int = 42
    n_jobs: int = 1

    models_: dict[str, LGBMRegressor] = field(default_factory=dict, init=False)
    feature_names_: dict[str, list[str]] = field(default_factory=dict, init=False)
    feature_importances_: dict[str, dict[str, float]] = field(default_factory=dict, init=False)

    def _make_regressor(self) -> LGBMRegressor:
        return LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=-1,
        )

    def _features(self, df: pd.DataFrame, target: str) -> pd.DataFrame:
        return build_diurnal_features(
            df, target, lags=self.lags, win_6h=self.win_6h, win_24h=self.win_24h
        )

    def fit(self, data: pd.DataFrame | Sequence[pd.DataFrame]) -> LGBMDiurnalBaseline:
        """Обучает LightGBM-регрессоры строго по точкам ``label == False``."""
        frames = _as_frames(data)
        self.models_.clear()
        self.feature_names_.clear()
        self.feature_importances_.clear()

        for ch in self.channels:
            xs: list[pd.DataFrame] = []
            ys: list[pd.Series] = []
            for df in frames:
                _validate_datetime_index(df)
                if ch not in df.columns or "label" not in df.columns:
                    continue
                x_all = self._features(df, ch)
                y_all = pd.to_numeric(df[ch], errors="coerce").astype(float)
                mask = (~df["label"].astype(bool)) & y_all.notna()
                if mask.any():
                    xs.append(x_all.loc[mask])
                    ys.append(y_all.loc[mask])
            if not xs:
                raise ValueError(f"нет нормальных точек (label == False) для обучения канала {ch!r}")

            x_tr = pd.concat(xs, axis=0)
            y_tr = pd.concat(ys, axis=0)
            reg = self._make_regressor()
            reg.fit(x_tr, y_tr)

            self.models_[ch] = reg
            cols = list(x_tr.columns)
            self.feature_names_[ch] = cols
            self.feature_importances_[ch] = {
                name: float(imp) for name, imp in zip(cols, reg.feature_importances_)
            }
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        idx = _validate_datetime_index(df)
        if not self.models_:
            raise RuntimeError("модель не обучена — сначала вызовите fit()")
        out = pd.DataFrame(index=idx)
        for ch in self.channels:
            if ch not in self.models_ or ch not in df.columns:
                continue
            x = self._features(df, ch)[self.feature_names_[ch]]
            out[ch] = pd.Series(self.models_[ch].predict(x), index=idx, dtype=float)
        return out

    def top_features(self, channel: str, n: int = 10) -> list[tuple[str, float]]:
        """Возвращает топ-N признаков LightGBM по важности для указанного канала."""
        if channel not in self.feature_importances_:
            raise KeyError(f"нет важностей признаков для канала {channel!r}")
        return sorted(self.feature_importances_[channel].items(), key=lambda kv: -kv[1])[:n]
