"""Тесты объяснимости классификатора (Explainable AI: SHAP и Event.explanation)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from riverml.alarm.levels import AlarmConfig
from riverml.models.classifier import (
    CLASS_NAMES,
    FEATURE_LABELS_RU,
    FEATURE_NAMES,
    explain,
    load_classifier,
)
from riverml.models.rules import RuleClassifier
from riverml.schemas import CameraFeatures, Context, Event, EventType, ExplanationItem, Level, Telemetry
from riverml.service import NodePipeline, RiverService, load_mad_params, run_replay

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "exports" / "models" / "classifier.pkl"
SYNTH_DIR = ROOT / "data" / "sessions_synth"


def test_feature_labels_ru_covers_all_features():
    assert set(FEATURE_LABELS_RU.keys()) == set(FEATURE_NAMES)
    assert len(set(FEATURE_LABELS_RU.values())) == len(FEATURE_NAMES)
    assert all(isinstance(v, str) and v.strip() for v in FEATURE_LABELS_RU.values())


def test_explain_catboost_acid_and_sparse_nan_filtering():
    assert MODEL_PATH.exists(), "ожидается обученная модель exports/models/classifier.pkl"
    model = load_classifier(MODEL_PATH)

    # 1. Разреженное окно с delta_ph=-1.2, delta_ec25=+150 и NaN в остальных признаках
    sparse_features = {
        "delta_ph": -1.2,
        "delta_ec25": 150.0,
        "baseline_ec25": 400.0,
    }
    expl_sparse = explain(sparse_features, model, predicted_class=EventType.ACID, top_k=3)
    assert len(expl_sparse) == 3
    ru_labels = set(FEATURE_LABELS_RU.values())
    for item in expl_sparse:
        assert set(item.keys()) == {"feature", "value", "contribution"}
        assert item["feature"] in ru_labels
        assert isinstance(item["value"], float) and math.isfinite(item["value"])
        assert isinstance(item["contribution"], float) and 0.0 <= item["contribution"] <= 100.0

    # Главные причины при delta_ph=-1.2, delta_ec25=+150 — изменение pH и/или EC25
    assert expl_sparse[0]["feature"] == FEATURE_LABELS_RU["delta_ph"]
    assert expl_sparse[0]["value"] == pytest.approx(-1.2)
    top_features = {item["feature"] for item in expl_sparse}
    assert top_features & {FEATURE_LABELS_RU["delta_ec25"], FEATURE_LABELS_RU["rel_delta_ec25"]}

    # 2. Полное синтетическое окно acid (без явного predicted_class -> argmax от predict_proba)
    full_acid = {
        "delta_ph": -1.5,
        "slope_ph": -0.025,
        "max_abs_delta_ph": 1.5,
        "baseline_ph": 7.2,
        "delta_ec25": 60.0,
        "slope_ec25": 1.0,
        "max_abs_delta_ec25": 60.0,
        "baseline_ec25": 400.0,
        "delta_t_water": 0.0,
        "slope_t_water": 0.0,
        "max_abs_delta_t_water": 0.05,
        "baseline_t_water": 14.0,
        "delta_dE": 0.1,
        "slope_dE": 0.0,
        "max_abs_delta_dE": 0.2,
        "baseline_dE": 0.3,
        "current_dE": 0.4,
        "delta_turbidity": 0.0,
        "slope_turbidity": 0.0,
        "max_abs_delta_turbidity": 0.01,
        "baseline_turbidity": 0.02,
        "current_turbidity": 0.02,
        "delta_foam_frac": 0.0,
        "slope_foam_frac": 0.0,
        "max_abs_delta_foam_frac": 0.0,
        "baseline_foam_frac": 0.0,
        "current_foam_frac": 0.0,
    }
    expl_full = explain(full_acid, model, top_k=3)
    assert len(expl_full) == 3
    assert expl_full[0]["feature"] in {FEATURE_LABELS_RU["delta_ph"], FEATURE_LABELS_RU["max_abs_delta_ph"]}
    assert expl_full[0]["contribution"] > 20.0
    assert sum(item["contribution"] for item in expl_full) <= 100.1


def test_explain_lgbm_and_rules_fallbacks():
    rng = np.random.default_rng(7)
    rows = []
    labels = []
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        for _ in range(8):
            row = {name: float(rng.normal(0.0, 0.05)) for name in FEATURE_NAMES}
            if cls_name == "acid":
                row["delta_ph"] = -1.2
                row["max_abs_delta_ph"] = 1.2
            elif cls_name == "warm":
                row["delta_t_water"] = 5.0
                row["max_abs_delta_t_water"] = 5.0
            elif cls_name == "salt":
                row["delta_ec25"] = 200.0
                row["baseline_ec25"] = 400.0
                row["rel_delta_ec25"] = 0.5
            rows.append(row)
            labels.append(cls_name)

    X = pd.DataFrame(rows, columns=list(FEATURE_NAMES))
    y = np.asarray(labels, dtype=object)
    lgbm = LGBMClassifier(n_estimators=20, learning_rate=0.1, num_leaves=7, min_child_samples=2, random_state=42, n_jobs=1, verbose=-1)
    lgbm.fit(X, y)

    lgbm_artifact = {
        "model_name": "lgbm",
        "model_version": "lgbm-test",
        "estimator": lgbm,
        "classes": list(CLASS_NAMES),
        "feature_names": list(FEATURE_NAMES),
    }
    expl_lgbm = explain({"delta_ph": -1.2, "max_abs_delta_ph": 1.2, "delta_ec25": 20.0, "baseline_ec25": 400.0}, lgbm_artifact, predicted_class="acid", top_k=3)
    assert len(expl_lgbm) == 3
    assert {item["feature"] for item in expl_lgbm} & {FEATURE_LABELS_RU["delta_ph"], FEATURE_LABELS_RU["max_abs_delta_ph"]}

    rule_clf = RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml")
    expl_rules_sparse = explain({"delta_ph": -1.2, "delta_ec25": 150.0, "baseline_ec25": 400.0}, rule_clf, predicted_class=EventType.ACID, top_k=3)
    assert len(expl_rules_sparse) == 2
    assert expl_rules_sparse[0]["feature"] == FEATURE_LABELS_RU["delta_ph"]
    assert math.isclose(sum(item["contribution"] for item in expl_rules_sparse), 100.0, abs_tol=0.3)

    expl_rules_full = explain(
        {"delta_ph": -1.2, "delta_ec25": 150.0, "baseline_ec25": 400.0, "delta_t_water": 0.5, "current_dE": 0.5},
        rule_clf,
        predicted_class=EventType.ACID,
        top_k=3,
    )
    assert len(expl_rules_full) == 3
    assert expl_rules_full[0]["feature"] == FEATURE_LABELS_RU["delta_ph"]
    assert 90.0 < sum(item["contribution"] for item in expl_rules_full) <= 100.1


def test_event_schema_explanation_backward_compat_and_roundtrip():
    # Старый контракт без explanation -> по умолчанию None
    ev_legacy = Event(
        event_id="e-legacy",
        node="post-1",
        ts=10.0,
        level=Level.ORANGE,
        event_type=EventType.ACID,
        proba={EventType.ACID: 0.9},
        model_version="rules-1",
    )
    assert ev_legacy.explanation is None
    raw_legacy = json.loads(ev_legacy.model_dump_json(by_alias=True))
    assert raw_legacy["explanation"] is None
    assert Event.model_validate(raw_legacy).explanation is None

    # Новый контракт с explanation
    items = [
        ExplanationItem(feature="ΔpH", value=-1.2, contribution=45.0),
        ExplanationItem(feature="ΔEC25 (мкСм/см)", value=150.0, contribution=30.0),
        ExplanationItem(feature="скорость изменения pH", value=-0.02, contribution=15.0),
    ]
    ev_xai = Event(
        event_id="e-xai",
        node="post-1",
        ts=20.0,
        level=Level.ORANGE,
        event_type=EventType.ACID,
        proba={EventType.ACID: 0.95},
        explanation=items,
        model_version="catboost-1",
    )
    dumped = ev_xai.model_dump_json(by_alias=True)
    parsed = Event.model_validate_json(dumped)
    assert parsed.explanation is not None
    assert len(parsed.explanation) == 3
    assert parsed.explanation[0].feature == "ΔpH"
    assert parsed.explanation[0].value == pytest.approx(-1.2)
    assert parsed.explanation[0].contribution == pytest.approx(45.0)


def test_river_service_populates_explanation_with_ml_model(tmp_path: Path):
    assert MODEL_PATH.exists()
    ml_model = load_classifier(MODEL_PATH)
    mad = load_mad_params(ROOT / "configs" / "detector.yaml")
    alarm = AlarmConfig.from_yaml(ROOT / "configs" / "alarm.yaml")
    rules = RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml")

    # 1. Реальная синтетическая сессия acid с ML-моделью -> Event.explanation из 3 пунктов
    acid_dir = SYNTH_DIR / "synth_acid_01"
    if acid_dir.exists():
        svc = RiverService(
            mad,
            alarm,
            rules,
            out_path=tmp_path / "events_acid.jsonl",
            ml_model=ml_model,
            model_version="catboost-1",
        )
        events = run_replay(acid_dir, svc, speed=0.0)
        acid_events = [ev for ev in events if ev.event_type is EventType.ACID]
        assert acid_events
        ev = acid_events[-1]
        assert ev.explanation is not None
        assert len(ev.explanation) == 3
        ru_labels = set(FEATURE_LABELS_RU.values())
        for item in ev.explanation:
            assert item.feature in ru_labels
            assert math.isfinite(item.value)
            assert 0.0 <= item.contribution <= 100.0
        assert {item.feature for item in ev.explanation} & {
            FEATURE_LABELS_RU["delta_ph"],
            FEATURE_LABELS_RU["max_abs_delta_ph"],
        }

    # 2. С RuleClassifier (ml_model=None) explanation остаётся None
    pipe_rules = NodePipeline("post-rules", mad, alarm, rules)
    t0 = 1_700_000_000.0
    for seq, dt in enumerate(range(0, 120, 5), start=1):
        ts = t0 + dt
        pipe_rules.ingest_telemetry(Telemetry(node="post-rules", ts=int(ts), seq=seq, ph=7.2, ec_us_cm=400.0, t_water_c=14.0, recv_ts=ts))
        pipe_rules.step(ts, context=Context())
    rules_events: list[Event] = []
    for seq, dt in enumerate(range(120, 160, 5), start=100):
        ts = t0 + dt
        pipe_rules.ingest_telemetry(Telemetry(node="post-rules", ts=int(ts), seq=seq, ph=5.8, ec_us_cm=450.0, t_water_c=14.0, recv_ts=ts))
        ev = pipe_rules.step(ts, context=Context())
        if ev is not None:
            rules_events.append(ev)
    assert rules_events
    assert all(ev.explanation is None for ev in rules_events)

    # 3. В camera_only режиме с ML-моделью не падает и заполняет конечные 3 причины
    pipe_cam = NodePipeline("cam-post", mad, alarm, rules, ml_model=ml_model, model_version="catboost-1", camera_only=True)
    for dt in range(0, 120, 5):
        ts = t0 + dt
        pipe_cam.ingest_camera(CameraFeatures(node="cam-post", recv_ts=ts, L=55.0, a=0.0, b=0.0, dE=0.3, turbidity=0.02, foam_frac=0.0, texture=10.0))
        pipe_cam.step(ts, context=Context())
    cam_events: list[Event] = []
    for dt in range(120, 160, 5):
        ts = t0 + dt
        pipe_cam.ingest_camera(CameraFeatures(node="cam-post", recv_ts=ts, L=50.0, a=1.0, b=2.0, dE=15.0, turbidity=0.02, foam_frac=0.0, texture=10.0))
        ev = pipe_cam.step(ts, context=Context())
        if ev is not None:
            cam_events.append(ev)
    assert cam_events
    assert cam_events[-1].explanation is not None
    assert len(cam_events[-1].explanation) == 3
    assert all(math.isfinite(item.value) for item in cam_events[-1].explanation)
