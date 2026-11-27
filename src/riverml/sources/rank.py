"""Ранжирование источников загрязнения и оценка времени сброса (t_release)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from riverml.schemas import EventType, Suspect

ALLOWED_SOURCE_TYPES: frozenset[str] = frozenset(
    {"tailings", "mine", "wwtp", "industrial", "agro"}
)


@dataclass(frozen=True)
class SourceObject:
    """Потенциальный объект-источник вверх по течению от поста."""

    id: str
    name: str
    type: str
    lat: float
    lon: float
    river_km: float

    def __post_init__(self) -> None:
        if self.type not in ALLOWED_SOURCE_TYPES:
            raise ValueError(
                f"Unknown source type {self.type!r}; expected one of {sorted(ALLOWED_SOURCE_TYPES)}"
            )
        if self.river_km < 0:
            raise ValueError(f"river_km must be >= 0, got {self.river_km}")


@dataclass(frozen=True)
class SourcesConfig:
    """Конфигурация источников, параметров затухания/течения и матрицы весов."""

    decay_length_km: float
    flow_speed_kmh: float
    weights: dict[str, dict[str, float]]
    sources: tuple[SourceObject, ...]

    def __post_init__(self) -> None:
        if self.decay_length_km <= 0:
            raise ValueError("decay_length_km must be > 0")
        if self.flow_speed_kmh <= 0:
            raise ValueError("flow_speed_kmh must be > 0")


@dataclass(frozen=True)
class ReleaseEstimate:
    """Оценка времени сброса по одному посту."""

    source_id: str
    source_name: str
    source_type: str
    river_km: float
    t_release_s: float
    travel_time_h: float


@dataclass(frozen=True)
class TwoPostReleaseEstimate:
    """Согласованная оценка времени сброса по двум постам."""

    source_id: str
    source_name: str
    source_type: str
    river_km: float
    t_release_post1_s: float
    t_release_post2_s: float
    t_release_s: float
    discrepancy_s: float
    travel_time_post1_h: float
    travel_time_post2_h: float


def load_sources_config(path: Path | str) -> SourcesConfig:
    """Загружает конфигурацию источников из YAML-файла."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    sources = tuple(
        SourceObject(
            id=str(item["id"]),
            name=str(item["name"]),
            type=str(item["type"]),
            lat=float(item["lat"]),
            lon=float(item["lon"]),
            river_km=float(item["river_km"]),
        )
        for item in raw["sources"]
    )
    weights = {
        str(ev_type): {str(src_type): float(w) for src_type, w in mapping.items()}
        for ev_type, mapping in raw["weights"].items()
    }
    return SourcesConfig(
        decay_length_km=float(raw["decay_length_km"]),
        flow_speed_kmh=float(raw["flow_speed_kmh"]),
        weights=weights,
        sources=sources,
    )


def rank_suspects(
    event_type: EventType | str,
    cfg: SourcesConfig,
    *,
    top_k: int = 3,
    normalize: Literal["sum", "max", "raw"] = "sum",
) -> list[Suspect]:
    """Ранжирует источники по формуле ``score = match * exp(-river_km / L)``.

    Возвращает до ``top_k`` объектов ``riverml.schemas.Suspect`` с нормированным
    ``score in [0, 1]``.
    """
    if top_k <= 0:
        return []
    ev_key = EventType(event_type).value
    type_weights = cfg.weights.get(ev_key, {})

    scored: list[tuple[SourceObject, float]] = []
    for src in cfg.sources:
        match = float(type_weights.get(src.type, 0.0))
        if match <= 0.0:
            continue
        raw = match * math.exp(-src.river_km / cfg.decay_length_km)
        if raw > 0.0:
            scored.append((src, raw))

    if not scored:
        return []

    if normalize == "sum":
        denom = sum(val for _, val in scored)
    elif normalize == "max":
        denom = max(val for _, val in scored)
    elif normalize == "raw":
        denom = 1.0
    else:
        raise ValueError(f"Unknown normalize mode: {normalize!r}")

    if denom <= 0.0:
        return []

    scored.sort(key=lambda item: (-item[1], item[0].river_km, item[0].id))
    suspects: list[Suspect] = []
    for src, raw in scored[:top_k]:
        score = min(1.0, max(0.0, raw / denom))
        suspects.append(Suspect(id=src.id, type=src.type, score=score))
    return suspects


def estimate_release_time(
    t_detect_s: float,
    river_km: float,
    flow_speed_kmh: float,
) -> float:
    """Оценка времени сброса ``t_release = t_detect - (river_km / v) * 3600`` (unix s)."""
    if river_km < 0:
        raise ValueError("river_km must be >= 0")
    if flow_speed_kmh <= 0:
        raise ValueError("flow_speed_kmh must be > 0")
    travel_s = (float(river_km) / float(flow_speed_kmh)) * 3600.0
    return float(t_detect_s) - travel_s


def estimate_release_for_sources(
    t_detect_s: float,
    cfg: SourcesConfig,
    suspects: list[Suspect] | None = None,
) -> list[ReleaseEstimate]:
    """Считает ``t_release`` для списка кандидатов (или всех источников в cfg)."""
    by_id = {src.id: src for src in cfg.sources}
    if suspects is None:
        ordered = list(cfg.sources)
    else:
        ordered = [by_id[s.id] for s in suspects if s.id in by_id]

    out: list[ReleaseEstimate] = []
    for src in ordered:
        travel_h = src.river_km / cfg.flow_speed_kmh
        t_rel = estimate_release_time(t_detect_s, src.river_km, cfg.flow_speed_kmh)
        out.append(
            ReleaseEstimate(
                source_id=src.id,
                source_name=src.name,
                source_type=src.type,
                river_km=src.river_km,
                t_release_s=t_rel,
                travel_time_h=travel_h,
            )
        )
    return out


def estimate_release_two_posts(
    t_detect_1_s: float,
    t_detect_2_s: float,
    cfg: SourcesConfig,
    *,
    post_1_km: float = 0.0,
    post_2_km: float = -5.0,
    suspects: list[Suspect] | None = None,
) -> dict[str, Any]:
    """Согласованная оценка времени сброса по двум постам.

    Координаты по реке задаются в км вверх по течению от базового поста ``post-1``
    (``post_1_km = 0.0``). Пост ``post-2`` может находиться ниже по течению
    (например, ``post_2_km = -5.0`` — 5 км ниже по течению от ``post-1``) или выше.
    Рассматриваются кандидаты, расположенные выше по течению относительно обоих постов
    (``src.river_km >= max(post_1_km, post_2_km)``).
    """
    by_id = {src.id: src for src in cfg.sources}
    if suspects is None:
        candidates = list(cfg.sources)
    else:
        candidates = [by_id[s.id] for s in suspects if s.id in by_id]

    upstream_bound = max(post_1_km, post_2_km)
    eligible = [s for s in candidates if s.river_km >= upstream_bound]

    observed_lag_s = float(t_detect_2_s) - float(t_detect_1_s)
    inter_post_km = float(post_1_km) - float(post_2_km)
    expected_lag_s = (inter_post_km / cfg.flow_speed_kmh) * 3600.0
    implied_speed_kmh = (
        inter_post_km / (observed_lag_s / 3600.0)
        if observed_lag_s != 0.0 and inter_post_km != 0.0
        else None
    )

    estimates: list[TwoPostReleaseEstimate] = []
    for src in eligible:
        dist_1_km = src.river_km - post_1_km
        dist_2_km = src.river_km - post_2_km
        travel_1_h = dist_1_km / cfg.flow_speed_kmh
        travel_2_h = dist_2_km / cfg.flow_speed_kmh
        t_rel_1 = estimate_release_time(t_detect_1_s, dist_1_km, cfg.flow_speed_kmh)
        t_rel_2 = estimate_release_time(t_detect_2_s, dist_2_km, cfg.flow_speed_kmh)
        estimates.append(
            TwoPostReleaseEstimate(
                source_id=src.id,
                source_name=src.name,
                source_type=src.type,
                river_km=src.river_km,
                t_release_post1_s=t_rel_1,
                t_release_post2_s=t_rel_2,
                t_release_s=0.5 * (t_rel_1 + t_rel_2),
                discrepancy_s=abs(t_rel_1 - t_rel_2),
                travel_time_post1_h=travel_1_h,
                travel_time_post2_h=travel_2_h,
            )
        )

    return {
        "post_1_km": float(post_1_km),
        "post_2_km": float(post_2_km),
        "t_detect_1_s": float(t_detect_1_s),
        "t_detect_2_s": float(t_detect_2_s),
        "flow_speed_kmh": cfg.flow_speed_kmh,
        "observed_lag_s": observed_lag_s,
        "expected_lag_s": expected_lag_s,
        "lag_mismatch_s": abs(observed_lag_s - expected_lag_s),
        "implied_flow_speed_kmh": implied_speed_kmh,
        "estimates": estimates,
    }
