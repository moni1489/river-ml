"""Эталон детектора аномалий с ESP32 (скользящая медиана + MAD).

Логика должна совпадать с прошивкой один в один: параметры из этого модуля
экспортируются в exports/detector_params.json и вшиваются в ESP32.

Для каждого канала:
    score = |x - median(window)| / (1.4826 * MAD(window) + eps)
    flag  = score > k
Тревога: >= min_channels каналов с флагом одновременно ИЛИ один канал с флагом
`consec` замеров подряд. Подозрение: хотя бы один флаг.

Пока состояние не normal, окно заморожено (аномальные значения не утаскивают базу).
Если заморозка длится > max_freeze замеров — окно сбрасывается (новая база),
иначе устойчивая смена режима реки держала бы тревогу вечно.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from riverml.schemas import EdgeState

MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class MadParams:
    window: int = 30
    k: float = 4.0
    consec: int = 3
    min_channels: int = 2
    max_freeze: int = 60
    eps: Mapping[str, float] = field(default_factory=lambda: {"ph": 0.02, "ec": 5.0, "t_water": 0.05, "turb": 0.01})

    def __post_init__(self) -> None:
        if self.window < 5 or self.k <= 0 or self.consec < 1 or self.min_channels < 1 or self.max_freeze < 1:
            raise ValueError(f"некорректные параметры: {self}")


class _Ring:
    __slots__ = ("_buf", "_cap", "n", "i", "_med_mad")

    def __init__(self, size: int) -> None:
        self._buf: list[float] = [0.0] * size
        self._cap = size
        self.n = 0
        self.i = 0
        self._med_mad: tuple[float, float] | None = None

    def push(self, x: float) -> None:
        self._buf[self.i] = x
        self.i = (self.i + 1) % self._cap
        if self.n < self._cap:
            self.n += 1
        self._med_mad = None

    def values(self) -> np.ndarray:
        return np.asarray(self._buf[: self.n] if self.n < self._cap else self._buf, dtype=np.float64)

    def med_mad(self) -> tuple[float, float]:
        cached = self._med_mad
        if cached is not None:
            return cached
        s = sorted(self._buf[: self.n] if self.n < self._cap else self._buf)
        n = len(s)
        mid = n >> 1
        med = s[mid] if n & 1 else 0.5 * (s[mid - 1] + s[mid])
        devs = sorted(abs(v - med) for v in s)
        mad = devs[mid] if n & 1 else 0.5 * (devs[mid - 1] + devs[mid])
        res = (med, mad)
        self._med_mad = res
        return res

    def clear(self) -> None:
        self.n = self.i = 0
        self._med_mad = None


@dataclass
class Step:
    state: EdgeState
    scores: dict[str, float]
    flags: list[str]
    severity: float  # max(score) / k; 0 на прогреве


class MadDetector:
    def __init__(self, params: MadParams, channels: Iterable[str]) -> None:
        self.p = params
        self.channels = tuple(channels)
        missing = [c for c in self.channels if c not in params.eps]
        if missing:
            raise ValueError(f"нет eps для каналов {missing}")
        self._win = {c: _Ring(params.window) for c in self.channels}
        self._run = dict.fromkeys(self.channels, 0)
        self._frozen = 0
        self.state = EdgeState.NORMAL

    def _score(self, ch: str, x: float) -> float | None:
        w = self._win[ch]
        if w.n < max(5, self.p.window // 2):  # прогрев
            return None
        med, mad = w.med_mad()
        return abs(x - med) / (MAD_TO_SIGMA * mad + self.p.eps[ch])

    def update(self, sample: Mapping[str, float | None]) -> Step:
        scores: dict[str, float] = {}
        flags: list[str] = []
        for ch in self.channels:
            x = sample.get(ch)
            if x is None or not math.isfinite(x):
                self._run[ch] = 0
                continue
            s = self._score(ch, x)
            if s is None:
                continue
            scores[ch] = s
            if s > self.p.k:
                flags.append(ch)
                self._run[ch] += 1
            else:
                self._run[ch] = 0

        if len(flags) >= self.p.min_channels or any(r >= self.p.consec for r in self._run.values()):
            state = EdgeState.ALARM
        elif flags:
            state = EdgeState.SUSPECT
        else:
            state = EdgeState.NORMAL

        if state is EdgeState.NORMAL:
            self._frozen = 0
            self._push(sample)
        else:
            self._frozen += 1
            if self._frozen > self.p.max_freeze:  # смена режима → новая база
                for w in self._win.values():
                    w.clear()
                self._run = dict.fromkeys(self.channels, 0)
                self._frozen = 0
                self._push(sample)
                state = EdgeState.NORMAL

        self.state = state
        sev = max(scores.values(), default=0.0) / self.p.k
        return Step(state, scores, flags, sev)

    def _push(self, sample: Mapping[str, float | None]) -> None:
        for ch in self.channels:
            x = sample.get(ch)
            if x is not None and math.isfinite(x):
                self._win[ch].push(float(x))


def run_detector(values: np.ndarray, channels: tuple[str, ...], params: MadParams) -> np.ndarray:
    """values: (n, len(channels)) с NaN для пропусков → массив состояний (0/1/2)."""
    det = MadDetector(params, channels)
    out = np.zeros(len(values), dtype=np.int8)
    code = {EdgeState.NORMAL: 0, EdgeState.SUSPECT: 1, EdgeState.ALARM: 2}
    for i, row in enumerate(values):
        out[i] = code[det.update(dict(zip(channels, row.tolist()))).state]
    return out
