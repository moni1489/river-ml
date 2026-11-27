import json
import math
from pathlib import Path

import numpy as np
import pytest

from riverml.features.window import FeatureWindow, compute_ec25
from riverml.models.rules import RuleClassifier
from riverml.schemas import CameraFeatures, EdgeState, Event, EventType, Level, Telemetry
from riverml.service import main as service_main

ROOT = Path(__file__).resolve().parents[1]


def test_ec25_compensation():
    # Готовое ec25_us_cm возвращается без пересчёта
    assert compute_ec25(500.0, 480.0, 10.0) == pytest.approx(480.0)
    # Компенсация по температуре: ec / (1 + 0.02 * (T - 25))
    assert compute_ec25(400.0, None, 15.0) == pytest.approx(400.0 / (1.0 + 0.02 * (15.0 - 25.0)))
    # При отсутствии температуры принимается T = 25 °C -> ec25 = ec
    assert compute_ec25(450.0, None, None) == pytest.approx(450.0)
    assert compute_ec25(None, None, 20.0) is None


def test_feature_window_baseline_freeze_and_slope():
    fw = FeatureWindow(buffer_s=300.0, feature_s=60.0, baseline_s=120.0)

    # 3 минуты нормальной работы (t = 0..175 с шагом 5 с):
    # первые 60 с ph=7.5, последние 120 с (t=60..175) ph=7.0 -> 2-мин медиана = 7.0
    for i, t in enumerate(range(0, 180, 5)):
        ph = 7.5 if t < 60 else 7.0
        fw.push_telemetry(
            Telemetry(node="post-1", ts=1000 + t, seq=i, ph=ph, ec_us_cm=400.0, t_water_c=25.0, recv_ts=float(t))
        )
        wf_norm = fw.compute(float(t), state=EdgeState.NORMAL)

    assert not wf_norm.frozen
    assert wf_norm.baseline["ph"] == pytest.approx(7.0)

    # На t=180..210: первый suspect/alarm с линейным падением pH (-0.02 / с)
    for idx, t in enumerate(range(180, 215, 5)):
        ph_val = 7.0 - 0.02 * (t - 175)
        fw.push_telemetry(
            Telemetry(
                node="post-1",
                ts=1000 + t,
                seq=36 + idx,
                ph=ph_val,
                ec_us_cm=400.0,
                t_water_c=25.0,
                recv_ts=float(t),
            )
        )
        wf = fw.compute(float(t), state=EdgeState.SUSPECT if t == 180 else EdgeState.ALARM)

    assert wf.frozen
    # База заморожена на медиане 2 минут до первого suspect (t=60..175) == 7.0
    assert wf.baseline["ph"] == pytest.approx(7.0)
    # Текущее pH = 7.0 - 0.02 * 35 = 6.3 -> delta = -0.7
    assert wf.delta["ph"] == pytest.approx(-0.7)
    assert wf.max_abs_delta["ph"] == pytest.approx(0.7)
    # В окне 60 с (t=155..210): сначала плато 7.0 (155..175), затем линейный спад (180..210)
    assert wf.slope["ph"] < 0.0

    # Проверка точного линейного наклона на чистом линейном участке за 60 с
    fw_lin = FeatureWindow()
    for i, t in enumerate(range(0, 65, 5)):
        fw_lin.push_telemetry(
            Telemetry(node="post-1", ts=t, seq=i, ph=7.0 + 0.01 * t, recv_ts=float(t))
        )
    wf_lin = fw_lin.compute(60.0, state=EdgeState.NORMAL)
    assert wf_lin.slope["ph"] == pytest.approx(0.01, rel=1e-6)

    # При возвращении в NORMAL база размораживается
    fw.push_telemetry(
        Telemetry(node="post-1", ts=1300, seq=100, ph=7.2, ec_us_cm=400.0, t_water_c=25.0, recv_ts=300.0)
    )
    wf_back = fw.compute(300.0, state=EdgeState.NORMAL)
    assert not wf_back.frozen


def test_rules_classifier_all_classes():
    clf = RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml")

    ev, proba = clf.classify(delta_ph=-0.5)
    assert ev is EventType.ACID and math.isclose(sum(proba.values()), 1.0)

    ev, proba = clf.classify(delta_ph=0.6)
    assert ev is EventType.ALKALI and math.isclose(sum(proba.values()), 1.0)

    ev, proba = clf.classify(delta_ec25=100.0, base_ec25=400.0, delta_ph=0.05)
    assert ev is EventType.SALT and math.isclose(sum(proba.values()), 1.0)

    # При |ΔpH| >= 0.2 соль не срабатывает, остаётся кислота
    ev, _ = clf.classify(delta_ec25=100.0, base_ec25=400.0, delta_ph=-0.5)
    assert ev is EventType.ACID

    ev, proba = clf.classify(delta_turbidity=0.25)
    assert ev is EventType.TURBID and math.isclose(sum(proba.values()), 1.0)

    ev, proba = clf.classify(dE=12.0, delta_turbidity=0.02)
    assert ev is EventType.COLOR and math.isclose(sum(proba.values()), 1.0)

    # При высокой мутности color не срабатывает, остаётся turbid
    ev, _ = clf.classify(dE=12.0, delta_turbidity=0.20)
    assert ev is EventType.TURBID

    ev, proba = clf.classify(foam_frac=0.05)
    assert ev is EventType.FOAM and math.isclose(sum(proba.values()), 1.0)

    ev, proba = clf.classify(delta_t_water=3.5)
    assert ev is EventType.WARM and math.isclose(sum(proba.values()), 1.0)

    ev, proba = clf.classify(delta_ph=0.05)
    assert ev is EventType.UNKNOWN and proba == {EventType.UNKNOWN: 1.0}

    ev, proba = clf.classify(delta_ph=-1.0, level=Level.GREEN)
    assert ev is EventType.NORMAL and proba == {EventType.NORMAL: 1.0}


def test_service_replay_acid_escalation(tmp_path: Path):
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    out_path = tmp_path / "events.jsonl"

    rng = np.random.default_rng(42)
    t0 = 1_700_000_000.0
    step_offset = 120.0  # 2 минуты нормы, затем ступенька
    total_s = 270        # +2.5 минуты после ступеньки (хватает для orange @ 60s, без ухода в red @ 180s)

    tel_lines: list[str] = []
    cam_lines: list[str] = []
    for seq, dt in enumerate(range(0, total_s + 1, 5), start=1):
        ts = t0 + dt
        is_step = dt >= step_offset
        ph = (7.2 - 1.2 if is_step else 7.2) + float(rng.normal(0, 0.005))
        # Кислота также повышает электропроводность (второй сигнал для AlarmMachine >= 2;
        # |ΔpH| = 1.2 >= 0.2, поэтому правило salt не срабатывает) и слегка мутит/подкрашивает воду ниже порогов rules.yaml
        ec = (520.0 if is_step else 400.0) + float(rng.normal(0, 1.5))
        t_water = 14.0 + float(rng.normal(0, 0.01))
        tel = Telemetry(
            node="post-1",
            ts=int(ts),
            seq=seq,
            ph=ph,
            ec_us_cm=ec,
            t_water_c=t_water,
            edge_state=EdgeState.ALARM if is_step else EdgeState.NORMAL,
            recv_ts=ts,
        )
        tel_lines.append(tel.model_dump_json())

        cam = CameraFeatures(
            node="post-1",
            recv_ts=ts + 0.1,
            L=55.0,
            a=1.0,
            b=2.0,
            dE=2.5 if is_step else 0.2,
            turbidity=0.05 if is_step else 0.0,
            foam_frac=0.0,
            texture=10.0,
            frame=f"frames/{seq:04d}.jpg",
        )
        cam_lines.append(cam.model_dump_json())

    (session_dir / "telemetry.jsonl").write_text("\n".join(tel_lines) + "\n", encoding="utf-8")
    (session_dir / "camera.jsonl").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")

    rc = service_main(
        [
            "--replay",
            str(session_dir),
            "--speed",
            "0",
            "--out",
            str(out_path),
            "--classifier",
            "rules",
            "--rules",
            str(ROOT / "configs" / "rules.yaml"),
            "--detector-config",
            str(ROOT / "configs" / "detector.yaml"),
            "--alarm-config",
            str(ROOT / "configs" / "alarm.yaml"),
        ]
    )
    assert rc == 0
    assert out_path.exists()

    raw_lines = [line for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    events = [Event.model_validate_json(line) for line in raw_lines]
    assert len(events) >= 3  # yellow + heartbeat(s) + orange

    levels = [e.level for e in events]
    assert Level.YELLOW in levels
    assert Level.ORANGE in levels
    idx_yellow = levels.index(Level.YELLOW)
    idx_orange = levels.index(Level.ORANGE)
    assert idx_yellow < idx_orange

    orange_ev = events[idx_orange]
    assert orange_ev.event_type is EventType.ACID
    assert math.isclose(sum(orange_ev.proba.values()), 1.0)
    assert orange_ev.baseline.ph == pytest.approx(7.2, abs=0.05)
    assert orange_ev.delta.ph == pytest.approx(-1.2, abs=0.05)
    assert orange_ev.duration_s > 0.0
    assert orange_ev.evidence.telemetry_seq is not None
    seq_min, seq_max = orange_ev.evidence.telemetry_seq
    assert seq_min < seq_max
    assert orange_ev.evidence.frame is not None

    # Все события инцидента имеют единый непустой event_id
    assert len({e.event_id for e in events}) == 1 and events[0].event_id

    step_ts = t0 + step_offset
    latency_to_orange_s = orange_ev.ts - step_ts
    assert 55.0 <= latency_to_orange_s <= 65.0
