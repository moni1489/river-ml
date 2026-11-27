"""Классификатор типа события по пороговым правилам из configs/rules.yaml."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from riverml.features.window import WindowFeatures
from riverml.schemas import EventType, Level


@dataclass(frozen=True)
class RuleConfig:
    model_version: str = "rules-1"
    acid_delta_ph_max: float = -0.3
    alkali_delta_ph_min: float = 0.3
    salt_rel_ec25_min: float = 0.15
    salt_abs_delta_ph_max: float = 0.2
    turbid_delta_turbidity_min: float = 0.15
    turbid_consec: int = 3
    color_de_min: float = 6.0
    color_delta_turbidity_max: float = 0.1
    color_consec: int = 3
    foam_frac_min: float = 0.02
    foam_consec: int = 3
    warm_delta_t_water_min: float = 2.0

    @classmethod
    def from_yaml(cls, path: Path | str) -> RuleConfig:
        c = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            model_version=str(c.get("model_version", "rules-1")),
            acid_delta_ph_max=float(c["acid"]["delta_ph_max"]),
            alkali_delta_ph_min=float(c["alkali"]["delta_ph_min"]),
            salt_rel_ec25_min=float(c["salt"]["rel_ec25_min"]),
            salt_abs_delta_ph_max=float(c["salt"]["abs_delta_ph_max"]),
            turbid_delta_turbidity_min=float(c["turbid"]["delta_turbidity_min"]),
            turbid_consec=int(c["turbid"].get("consec", 3)),
            color_de_min=float(c["color"]["de_min"]),
            color_delta_turbidity_max=float(c["color"]["delta_turbidity_max"]),
            color_consec=int(c["color"].get("consec", 3)),
            foam_frac_min=float(c["foam"]["foam_frac_min"]),
            foam_consec=int(c["foam"].get("consec", 3)),
            warm_delta_t_water_min=float(c["warm"]["delta_t_water_min"]),
        )


def _extract_inputs(
    features: WindowFeatures | Mapping[str, Any] | None,
    *,
    delta_ph: float | None,
    delta_ec25: float | None,
    base_ec25: float | None,
    delta_t_water: float | None,
    dE: float | None,
    delta_turbidity: float | None,
    foam_frac: float | None,
) -> dict[str, float | None]:
    vals: dict[str, float | None] = {
        "delta_ph": None,
        "delta_ec25": None,
        "base_ec25": None,
        "delta_t_water": None,
        "dE": None,
        "delta_turbidity": None,
        "foam_frac": None,
    }
    if isinstance(features, WindowFeatures):
        vals["delta_ph"] = features.delta.get("ph")
        vals["delta_ec25"] = features.delta.get("ec25")
        vals["base_ec25"] = features.baseline.get("ec25")
        vals["delta_t_water"] = features.delta.get("t_water")
        vals["dE"] = features.current.get("dE") if features.current.get("dE") is not None else features.delta.get("dE")
        vals["delta_turbidity"] = features.delta.get("turbidity")
        vals["foam_frac"] = features.current.get("foam_frac")
    elif isinstance(features, Mapping):
        for k in vals:
            if k in features:
                vals[k] = features[k]

    overrides = {
        "delta_ph": delta_ph,
        "delta_ec25": delta_ec25,
        "base_ec25": base_ec25,
        "delta_t_water": delta_t_water,
        "dE": dE,
        "delta_turbidity": delta_turbidity,
        "foam_frac": foam_frac,
    }
    for k, v in overrides.items():
        if v is not None:
            vals[k] = v
    return vals


class RuleClassifier:
    """Классификация события по порогам из configs/rules.yaml с нормированными уверенностями."""

    def __init__(self, cfg: RuleConfig | None = None) -> None:
        self.cfg = cfg or RuleConfig()

    @classmethod
    def from_yaml(cls, path: Path | str) -> RuleClassifier:
        return cls(RuleConfig.from_yaml(path))

    @property
    def model_version(self) -> str:
        return self.cfg.model_version

    def classify(
        self,
        features: WindowFeatures | Mapping[str, Any] | None = None,
        *,
        delta_ph: float | None = None,
        delta_ec25: float | None = None,
        base_ec25: float | None = None,
        delta_t_water: float | None = None,
        dE: float | None = None,
        delta_turbidity: float | None = None,
        foam_frac: float | None = None,
        level: Level | None = None,
    ) -> tuple[EventType, dict[EventType, float]]:
        if level is Level.GREEN:
            return EventType.NORMAL, {EventType.NORMAL: 1.0}

        x = _extract_inputs(
            features,
            delta_ph=delta_ph,
            delta_ec25=delta_ec25,
            base_ec25=base_ec25,
            delta_t_water=delta_t_water,
            dE=dE,
            delta_turbidity=delta_turbidity,
            foam_frac=foam_frac,
        )
        c = self.cfg
        scores: dict[EventType, float] = {}

        dph = x["delta_ph"]
        dec = x["delta_ec25"]
        bec = x["base_ec25"]
        dt = x["delta_t_water"]
        de = x["dE"]
        dturb = x["delta_turbidity"]
        foam = x["foam_frac"]

        if dph is not None and dph < c.acid_delta_ph_max:
            scores[EventType.ACID] = abs(dph) / abs(c.acid_delta_ph_max)

        if dph is not None and dph > c.alkali_delta_ph_min:
            scores[EventType.ALKALI] = dph / c.alkali_delta_ph_min

        if (
            dec is not None
            and bec is not None
            and bec > 0
            and (dec / bec) > c.salt_rel_ec25_min
            and (dph is None or abs(dph) < c.salt_abs_delta_ph_max)
        ):
            scores[EventType.SALT] = (dec / bec) / c.salt_rel_ec25_min

        if dturb is not None and dturb > c.turbid_delta_turbidity_min:
            scores[EventType.TURBID] = dturb / c.turbid_delta_turbidity_min

        if de is not None and de > c.color_de_min and (dturb is None or dturb < c.color_delta_turbidity_max):
            scores[EventType.COLOR] = de / c.color_de_min

        if foam is not None and foam > c.foam_frac_min:
            scores[EventType.FOAM] = foam / c.foam_frac_min

        if dt is not None and dt > c.warm_delta_t_water_min:
            scores[EventType.WARM] = dt / c.warm_delta_t_water_min

        if not scores:
            return EventType.UNKNOWN, {EventType.UNKNOWN: 1.0}

        total = sum(scores.values())
        proba = {et: sc / total for et, sc in scores.items()}
        best = max(scores, key=lambda et: scores[et])
        return best, proba
