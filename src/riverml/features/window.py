"""Буфер 5 мин, замораживаемая 2-минутная база и признаки окна 60 с."""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from riverml.schemas import Baseline, CameraFeatures, Delta, EdgeState, Telemetry

CHANNELS: tuple[str, ...] = ("ph", "ec25", "t_water", "dE", "turbidity", "foam_frac")
CAMERA_CHANNELS: tuple[str, ...] = ("dE", "turbidity", "foam_frac")
PHOTO_CAPTURE_MODES: tuple[str, ...] = ("photo_scheduled", "photo_burst")


def compute_ec25(
    ec_us_cm: float | None,
    ec25_us_cm: float | None,
    t_water_c: float | None,
    default_temp_c: float = 25.0,
) -> float | None:
    """Возвращает EC25 (мкСм/см): готовое значение или температурная компенсация по T=25 °C.

    Если `ec25_us_cm` отсутствует, но есть `ec_us_cm`, вычисляет
    `ec / (1 + 0.02 * (T - 25))`. При отсутствии `t_water_c` используется
    `default_temp_c = 25.0` °C (коэффициент 1.0, т.е. принимается EC25 = EC).
    """
    if ec25_us_cm is not None and math.isfinite(ec25_us_cm):
        return float(ec25_us_cm)
    if ec_us_cm is None or not math.isfinite(ec_us_cm):
        return None
    temp = float(t_water_c) if (t_water_c is not None and math.isfinite(t_water_c)) else default_temp_c
    denom = 1.0 + 0.02 * (temp - 25.0)
    if denom <= 1e-6:
        return None
    return float(ec_us_cm) / denom


def linear_slope(points: Sequence[tuple[float, float]]) -> float | None:
    """Линейный наклон (единиц/с) по точкам (t, y) методом наименьших квадратов."""
    if len(points) < 2:
        return None
    t = np.asarray([p[0] for p in points], dtype=np.float64)
    y = np.asarray([p[1] for p in points], dtype=np.float64)
    dt = t - t[0]
    dt_centered = dt - dt.mean()
    denom = float(np.sum(dt_centered * dt_centered))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(dt_centered * (y - y.mean())) / denom)


def _median_vals(points: Sequence[tuple[float, float]]) -> float | None:
    if not points:
        return None
    return float(np.median(np.asarray([v for _, v in points], dtype=np.float64)))


@dataclass(frozen=True)
class WindowFeatures:
    """Срез признаков за окно 60 с относительно 2-минутной нормальной базы."""

    ts: float
    baseline: dict[str, float | None]
    current: dict[str, float | None]
    delta: dict[str, float | None]
    slope: dict[str, float | None]
    max_abs_delta: dict[str, float | None]
    telemetry_seq: tuple[int, int] | None
    latest_frame: str | None
    frozen: bool

    def to_baseline_schema(self) -> Baseline:
        return Baseline(
            ph=self.baseline.get("ph"),
            ec25_us_cm=self.baseline.get("ec25"),
            t_water_c=self.baseline.get("t_water"),
        )

    def to_delta_schema(self) -> Delta:
        return Delta(
            ph=self.delta.get("ph"),
            ec25_us_cm=self.delta.get("ec25"),
            t_water_c=self.delta.get("t_water"),
            dE=self.delta.get("dE"),
            turbidity=self.delta.get("turbidity"),
        )


class FeatureWindow:
    """Скользящий буфер 300 с с заморозкой 2-минутной базы при suspect/alarm."""

    def __init__(
        self,
        buffer_s: float = 300.0,
        feature_s: float = 60.0,
        baseline_s: float = 120.0,
        photo_window_n: int = 5,
        photo_baseline_n: int = 6,
    ) -> None:
        if buffer_s <= 0 or feature_s <= 0 or baseline_s <= 0:
            raise ValueError("Длительности окон должны быть > 0")
        if feature_s > buffer_s or baseline_s > buffer_s:
            raise ValueError("feature_s и baseline_s не должны превышать buffer_s")
        if photo_window_n < 1 or photo_baseline_n < 1:
            raise ValueError("photo_window_n и photo_baseline_n должны быть >= 1")
        self.buffer_s = float(buffer_s)
        self.feature_s = float(feature_s)
        self.baseline_s = float(baseline_s)
        self.photo_window_n = int(photo_window_n)
        self.photo_baseline_n = int(photo_baseline_n)

        self._buf: dict[str, deque[tuple[float, float]]] = {ch: deque() for ch in CHANNELS}
        self._seq_buf: deque[tuple[float, int]] = deque()
        self._frame_buf: deque[tuple[float, str]] = deque()

        self._normal_hist: dict[str, deque[tuple[float, float]]] = {ch: deque() for ch in CHANNELS}
        self._frozen: bool = False
        self._frozen_baseline: dict[str, float | None] = dict.fromkeys(CHANNELS)
        self._committed_ts: float = -math.inf
        self._max_ts: float = -math.inf
        self._cam_is_photo: bool = False

    @property
    def frozen(self) -> bool:
        return self._frozen

    def _prune(self, ref_ts: float) -> None:
        cutoff = ref_ts - self.buffer_s
        min_photo_keep = max(self.photo_window_n, self.photo_baseline_n)
        for ch, q in self._buf.items():
            if self._cam_is_photo and ch in CAMERA_CHANNELS:
                while len(q) > min_photo_keep and q[0][0] < cutoff:
                    q.popleft()
            else:
                while q and q[0][0] < cutoff:
                    q.popleft()
        while self._seq_buf and self._seq_buf[0][0] < cutoff:
            self._seq_buf.popleft()
        if self._cam_is_photo:
            while len(self._frame_buf) > min_photo_keep and self._frame_buf[0][0] < cutoff:
                self._frame_buf.popleft()
        else:
            while self._frame_buf and self._frame_buf[0][0] < cutoff:
                self._frame_buf.popleft()

    def push_telemetry(self, msg: Telemetry) -> float:
        """Добавляет сообщение телеметрии в 5-минутный буфер и возвращает timestamp."""
        ts = float(msg.recv_ts if msg.recv_ts is not None else msg.ts)
        ec25 = compute_ec25(msg.ec_us_cm, msg.ec25_us_cm, msg.t_water_c)
        self._seq_buf.append((ts, int(msg.seq)))
        vals = {"ph": msg.ph, "ec25": ec25, "t_water": msg.t_water_c}
        for ch, val in vals.items():
            if val is not None and math.isfinite(val):
                self._buf[ch].append((ts, float(val)))
        self._max_ts = max(self._max_ts, ts)
        self._prune(self._max_ts)
        return ts

    def push_camera(self, msg: CameraFeatures) -> float:
        """Добавляет признаки камеры в буфер и возвращает timestamp."""
        ts = float(msg.recv_ts)
        self._cam_is_photo = msg.capture in PHOTO_CAPTURE_MODES
        vals = {"dE": msg.dE, "turbidity": msg.turbidity, "foam_frac": msg.foam_frac}
        for ch, val in vals.items():
            if val is not None and math.isfinite(val):
                self._buf[ch].append((ts, float(val)))
        if msg.frame:
            self._frame_buf.append((ts, msg.frame))
        self._max_ts = max(self._max_ts, ts)
        self._prune(self._max_ts)
        return ts

    def _update_baseline(self, now: float, state: EdgeState) -> dict[str, float | None]:
        base_cutoff = now - self.baseline_s
        if state is EdgeState.NORMAL:
            if self._frozen:
                self._frozen = False
                self._frozen_baseline = dict.fromkeys(CHANNELS)
            for ch in CHANNELS:
                nh = self._normal_hist[ch]
                for t, v in self._buf[ch]:
                    if self._committed_ts < t <= now:
                        nh.append((t, v))
                if self._cam_is_photo and ch in CAMERA_CHANNELS:
                    while len(nh) > self.photo_baseline_n:
                        nh.popleft()
                else:
                    while nh and nh[0][0] < base_cutoff:
                        nh.popleft()
            self._committed_ts = max(self._committed_ts, now)
            return {ch: _median_vals(self._normal_hist[ch]) for ch in CHANNELS}

        if not self._frozen:
            frozen: dict[str, float | None] = {}
            for ch in CHANNELS:
                if self._cam_is_photo and ch in CAMERA_CHANNELS:
                    pts = list(self._normal_hist[ch])[-self.photo_baseline_n :]
                else:
                    pts = [(t, v) for t, v in self._normal_hist[ch] if t >= base_cutoff]
                frozen[ch] = _median_vals(pts)
            self._frozen_baseline = frozen
            self._frozen = True
        self._committed_ts = max(self._committed_ts, now)
        return dict(self._frozen_baseline)

    def compute(self, now: float, state: EdgeState = EdgeState.NORMAL) -> WindowFeatures:
        """Обновляет состояние базы по `state` и вычисляет признаки окна (60 с или N снимков в photo-режиме)."""
        now = float(now)
        self._max_ts = max(self._max_ts, now)
        self._prune(self._max_ts)
        baseline = self._update_baseline(now, state)

        win_start = now - self.feature_s
        current: dict[str, float | None] = {}
        delta: dict[str, float | None] = {}
        slope: dict[str, float | None] = {}
        max_abs_delta: dict[str, float | None] = {}

        for ch in CHANNELS:
            if self._cam_is_photo and ch in CAMERA_CHANNELS:
                pts = sorted((p for p in self._buf[ch] if p[0] <= now), key=lambda p: p[0])[-self.photo_window_n :]
            else:
                pts = sorted((p for p in self._buf[ch] if win_start <= p[0] <= now), key=lambda p: p[0])
            cur = pts[-1][1] if pts else None
            base = baseline[ch]
            current[ch] = cur
            delta[ch] = (cur - base) if (cur is not None and base is not None) else None
            slope[ch] = linear_slope(pts)
            max_abs_delta[ch] = (
                max(abs(v - base) for _, v in pts) if (pts and base is not None) else None
            )

        seqs = [s for t, s in self._seq_buf if win_start <= t <= now]
        telemetry_seq = (min(seqs), max(seqs)) if seqs else None
        frames = [f for t, f in self._frame_buf if win_start <= t <= now]
        latest_frame = frames[-1] if frames else (self._frame_buf[-1][1] if self._frame_buf else None)

        return WindowFeatures(
            ts=now,
            baseline=baseline,
            current=current,
            delta=delta,
            slope=slope,
            max_abs_delta=max_abs_delta,
            telemetry_seq=telemetry_seq,
            latest_frame=latest_frame,
            frozen=self._frozen,
        )
