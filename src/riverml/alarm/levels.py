"""Автомат уровней тревоги с гистерезисом.

Повышение: условие уровня должно держаться непрерывно `enter_s` секунд.
Понижение: на один уровень, после `exit_s` секунд, когда текущий уровень не подтверждается.
Контекст (дождь, оттепель): уровень >= orange снижается на 1 и помечается как смыв.
Красный не снижается контекстом: сильное долгое событие важнее погоды.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from riverml.schemas import Level

ORDER = (Level.GREEN, Level.YELLOW, Level.ORANGE, Level.RED)


@dataclass(frozen=True)
class AlarmConfig:
    yellow_signals: int = 1
    yellow_s: float = 10
    orange_signals: int = 2
    orange_s: float = 60
    red_signals: int = 2
    red_severity: float = 3.0
    red_s: float = 180
    exit_s: float = 120
    rain_mm_24h: float = 5.0
    snowmelt_t_air_c: float = 0.0

    @classmethod
    def from_yaml(cls, path: Path) -> AlarmConfig:
        c = yaml.safe_load(path.read_text())
        return cls(
            yellow_signals=c["yellow"]["enter_signals"], yellow_s=c["yellow"]["enter_s"],
            orange_signals=c["orange"]["enter_signals"], orange_s=c["orange"]["enter_s"],
            red_signals=c["red"]["enter_signals"], red_severity=c["red"]["enter_severity"],
            red_s=c["red"]["enter_s"], exit_s=c["exit_s"],
            rain_mm_24h=c["context"]["rain_mm_24h"], snowmelt_t_air_c=c["context"]["snowmelt_t_air_c"],
        )


@dataclass
class LevelOut:
    level: Level
    raw_level: Level       # до поправки на контекст
    downgraded: bool
    changed: bool
    duration_s: float      # сколько длится текущее событие (уровень > green)


class AlarmMachine:
    def __init__(self, cfg: AlarmConfig) -> None:
        self.cfg = cfg
        self.level = Level.GREEN
        self._since: dict[Level, float | None] = dict.fromkeys(ORDER[1:])
        self._below_since: float | None = None
        self._event_start: float | None = None
        self._last_out = Level.GREEN

    def _conditions(self, n_signals: int, severity: float) -> dict[Level, bool]:
        c = self.cfg
        return {
            Level.YELLOW: n_signals >= c.yellow_signals,
            Level.ORANGE: n_signals >= c.orange_signals,
            Level.RED: n_signals >= c.red_signals and severity >= c.red_severity,
        }

    def update(
        self, t: float, n_signals: int, severity: float,
        rain_mm_24h: float | None = None, snowmelt: bool = False,
    ) -> LevelOut:
        cond = self._conditions(n_signals, severity)
        hold = {Level.YELLOW: self.cfg.yellow_s, Level.ORANGE: self.cfg.orange_s, Level.RED: self.cfg.red_s}

        for lv, ok in cond.items():
            if ok:
                self._since[lv] = self._since[lv] if self._since[lv] is not None else t
            else:
                self._since[lv] = None

        reached = Level.GREEN
        for lv in ORDER[1:]:
            s = self._since[lv]
            if s is not None and t - s >= hold[lv]:
                reached = lv

        cur, rch = ORDER.index(self.level), ORDER.index(reached)
        if rch > cur:
            self.level = reached
            self._below_since = None
        elif self.level is not Level.GREEN and not cond[self.level]:
            self._below_since = self._below_since if self._below_since is not None else t
            if t - self._below_since >= self.cfg.exit_s:
                self.level = ORDER[cur - 1]
                self._below_since = t if self.level is not Level.GREEN else None
        else:
            self._below_since = None

        if self.level is Level.GREEN:
            self._event_start = None
        elif self._event_start is None:
            self._event_start = t

        washout = snowmelt or (rain_mm_24h is not None and rain_mm_24h >= self.cfg.rain_mm_24h)
        out = self.level
        downgraded = washout and self.level is Level.ORANGE
        if downgraded:
            out = Level.YELLOW

        changed = out is not self._last_out
        self._last_out = out
        dur = 0.0 if self._event_start is None else t - self._event_start
        return LevelOut(out, self.level, downgraded, changed, dur)
