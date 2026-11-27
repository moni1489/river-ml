"""JSON-контракты между river-ml и основным репо.

Источник правды — эти модели. `riverml schemas` выгружает JSON Schema в schemas/,
основной репо валидирует входящие сообщения по ним.
"""
from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Level(StrEnum):
    GREEN = "green"
    YELLOW = "yellow"
    ORANGE = "orange"
    RED = "red"


class EventType(StrEnum):
    NORMAL = "normal"
    ACID = "acid"
    ALKALI = "alkali"
    SALT = "salt"
    TURBID = "turbid"
    COLOR = "color"
    FOAM = "foam"
    WARM = "warm"
    UNKNOWN = "unknown"


class EdgeState(StrEnum):
    NORMAL = "normal"
    SUSPECT = "suspect"
    ALARM = "alarm"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Telemetry(_Strict):
    """water/<node>/telemetry — от ESP32."""
    node: str
    ts: int = Field(description="unix time с ESP32 (может быть не синхронизирован)")
    seq: int
    ph: float | None = None
    ec_us_cm: float | None = None
    ec25_us_cm: float | None = None
    t_water_c: float | None = None
    light_raw: int | None = None
    edge_state: EdgeState = EdgeState.NORMAL
    recv_ts: float | None = Field(default=None, description="время приёма на сервере; по нему идёт склейка")


class CameraFeatures(_Strict):
    """water/<node>/camera — от vision-процесса."""
    node: str
    recv_ts: float
    L: float
    a: float
    b: float
    dE: float = Field(description="ΔE76 относительно базового кадра")
    turbidity: float = Field(description="падение контраста шахматки относительно базы, 0..1")
    foam_frac: float = Field(ge=0, le=1)
    texture: float
    dE_raw: float | None = Field(default=None, description="сырой ΔE76 до медианного сглаживания")
    turbidity_raw: float | None = Field(default=None, description="сырая мутность 1 - C/C_base без обрезки в [0, 1]")
    foam_frac_raw: float | None = Field(default=None, ge=0, le=1, description="сырая доля пены до сглаживания")
    contrast: float | None = Field(default=None, description="текущий контраст Майкельсона шахматки C")
    contrast_base: float | None = Field(default=None, description="базовый контраст шахматки C_base")
    frame_hash: str | None = Field(default=None, description="CRC32 уменьшенного кадра для отладки повторов")
    capture: Literal["video", "photo_scheduled", "photo_burst"] | None = Field(
        default=None,
        description="режим съёмки кадра: video, photo_scheduled или photo_burst",
    )
    frame: str | None = None


class Baseline(_Strict):
    ph: float | None = None
    ec25_us_cm: float | None = None
    t_water_c: float | None = None


class Delta(_Strict):
    ph: float | None = None
    ec25_us_cm: float | None = None
    t_water_c: float | None = None
    dE: float | None = None
    turbidity: float | None = None


class Context(_Strict):
    rain_mm_24h: float | None = None
    snowmelt: bool = False
    daylight: bool | None = None
    downgraded: bool = Field(default=False, description="уровень снижен из-за погоды (смыв)")


class Suspect(_Strict):
    id: str
    type: str
    score: float = Field(ge=0, le=1)


class Evidence(_Strict):
    telemetry_seq: tuple[int, int] | None = Field(default=None, description="диапазон seq замеров")
    frame: str | None = None


class ExplanationItem(_Strict):
    """Один фактор объяснения решения ML-модели (Explainable AI).

    `contribution` — относительный вклад признака в процентах `0..100`
    (`|shap_i| / sum(|shap|) * 100`).
    """

    feature: str = Field(description="Человекочитаемое название признака")
    value: float = Field(description="Значение признака в текущем окне")
    contribution: float = Field(
        ge=0.0,
        le=100.0,
        description="Относительный вклад признака в решение модели, % (0..100)",
    )


class Event(_Strict):
    """water/<node>/event — от river-ml (service.py)."""
    schema_: str = Field(default="event.v1", alias="schema")
    event_id: str
    node: str
    ts: float
    level: Level
    event_type: EventType
    proba: dict[EventType, float] = Field(default_factory=dict)
    signals: list[str] = Field(default_factory=list)
    baseline: Baseline = Baseline()
    delta: Delta = Delta()
    duration_s: float = 0.0
    context: Context = Context()
    suspects: list[Suspect] = Field(default_factory=list)
    evidence: Evidence = Evidence()
    explanation: list[ExplanationItem] | None = Field(
        default=None,
        description="Топ-K причин решения ML-классификатора",
    )
    model_version: str

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class DetectorParams(_Strict):
    """exports/detector_params.json — константы для прошивки ESP32."""
    window: int = Field(ge=5)
    k: float = Field(gt=0)
    consec: int = Field(ge=1)
    min_channels: int = Field(ge=1)
    max_freeze: int = Field(ge=1)
    eps: dict[str, float]
    tuned_on: str | None = None
    false_alarms_per_hour: float | None = None
    median_latency_samples: float | None = None
    event_recall: float | None = None


CONTRACTS: dict[str, type[BaseModel]] = {
    "telemetry": Telemetry,
    "camera": CameraFeatures,
    "event": Event,
    "detector_params": DetectorParams,
}


def export_schemas(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, model in CONTRACTS.items():
        p = out / f"{name}.schema.json"
        p.write_text(json.dumps(model.model_json_schema(by_alias=True), ensure_ascii=False, indent=2))
        written.append(p)
    return written
