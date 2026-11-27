"""Тесты ML-классификатора, сигналов камеры, пропадания камеры и режима --camera-only."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from riverml.alarm.levels import AlarmConfig
from riverml.models.classifier import CLASS_NAMES, load_classifier
from riverml.models.rules import RuleClassifier
from riverml.schemas import CameraFeatures, Context, EdgeState, Event, EventType, Level, Telemetry
from riverml.service import NodePipeline, load_mad_params, main as service_main

ROOT = Path(__file__).resolve().parents[1]
SYNTH_DIR = ROOT / "data" / "sessions_synth"
MODEL_PATH = ROOT / "exports" / "models" / "classifier.pkl"
CARD_PATH = ROOT / "exports" / "model_card.json"


def _write_camera_only_session(
    session_dir: Path,
    *,
    anomaly: str,
    t0: float = 1_700_000_000.0,
    step_offset: float = 120.0,
    total_s: int = 210,
) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7 if anomaly == "color" else 11)
    lines: list[str] = []
    for seq, dt in enumerate(range(0, total_s + 1, 5), start=1):
        ts = t0 + dt
        is_step = dt >= step_offset
        if anomaly == "color":
            dE = (16.0 if is_step else 0.4) + float(rng.normal(0.0, 0.05))
            turb = 0.04 + float(rng.normal(0.0, 0.002))
            foam = 0.002
        elif anomaly == "turbid":
            dE = (1.5 if is_step else 0.4) + float(rng.normal(0.0, 0.05))
            turb = (0.45 if is_step else 0.04) + float(rng.normal(0.0, 0.002))
            foam = 0.002
        else:
            raise ValueError(anomaly)

        cam = CameraFeatures(
            node="cam-node-1",
            recv_ts=ts,
            L=65.0,
            a=0.5,
            b=1.5,
            dE=max(0.0, dE),
            turbidity=max(0.0, min(1.0, turb)),
            foam_frac=foam,
            texture=14.0,
            frame=f"frames/{seq:04d}.jpg",
        )
        lines.append(cam.model_dump_json())
    (session_dir / "camera.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("session_name", "expected_type", "expected_signal"),
    [
        ("synth_color_01", EventType.COLOR, "camera_color"),
        ("synth_turbid_01", EventType.TURBID, "camera_turbid"),
    ],
)
def test_service_replay_synth_session_with_ml_model(
    tmp_path: Path,
    session_name: str,
    expected_type: EventType,
    expected_signal: str,
):
    assert MODEL_PATH.exists(), "ожидается обученная модель exports/models/classifier.pkl"
    assert CARD_PATH.exists(), "ожидается exports/model_card.json"
    card = json.loads(CARD_PATH.read_text(encoding="utf-8"))

    session_dir = SYNTH_DIR / session_name
    assert (session_dir / "camera.jsonl").exists()
    out_path = tmp_path / f"events_{session_name}.jsonl"

    rc = service_main(
        [
            "--replay",
            str(session_dir),
            "--speed",
            "0",
            "--out",
            str(out_path),
            "--classifier",
            "model",
            "--classifier-model",
            str(MODEL_PATH),
            "--model-card",
            str(CARD_PATH),
            "--rules",
            str(ROOT / "configs" / "rules.yaml"),
            "--detector-config",
            str(ROOT / "configs" / "detector.yaml"),
            "--alarm-config",
            str(ROOT / "configs" / "alarm.yaml"),
        ]
    )
    assert rc == 0
    events = [Event.model_validate_json(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert events

    expected_keys = {EventType(c) for c in CLASS_NAMES}
    assert any(ev.event_type is expected_type for ev in events)
    assert any(expected_signal in ev.signals for ev in events)

    for ev in events:
        assert ev.model_version == card["model_version"]
        assert set(ev.proba.keys()) == expected_keys
        assert math.isclose(sum(ev.proba.values()), 1.0, rel_tol=1e-5, abs_tol=1e-5)


@pytest.mark.parametrize("classifier_mode", ["model", "rules"])
def test_service_camera_only_color_and_turbid(tmp_path: Path, classifier_mode: str):
    # 1. Рост dE -> EventType.COLOR и "camera_color" в signals (без telemetry.jsonl)
    color_dir = tmp_path / f"cam_color_{classifier_mode}"
    color_out = tmp_path / f"events_color_{classifier_mode}.jsonl"
    _write_camera_only_session(color_dir, anomaly="color")
    assert not (color_dir / "telemetry.jsonl").exists()

    rc_color = service_main(
        [
            "--replay",
            str(color_dir),
            "--speed",
            "0",
            "--out",
            str(color_out),
            "--camera-only",
            "--classifier",
            classifier_mode,
            "--classifier-model",
            str(MODEL_PATH),
            "--model-card",
            str(CARD_PATH),
            "--rules",
            str(ROOT / "configs" / "rules.yaml"),
            "--detector-config",
            str(ROOT / "configs" / "detector.yaml"),
            "--alarm-config",
            str(ROOT / "configs" / "alarm.yaml"),
        ]
    )
    assert rc_color == 0
    color_events = [
        Event.model_validate_json(line) for line in color_out.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert color_events
    assert any(ev.event_type is EventType.COLOR and "camera_color" in ev.signals for ev in color_events)

    # 2. Рост turbidity -> EventType.TURBID и "camera_turbid" в signals (без telemetry.jsonl)
    turbid_dir = tmp_path / f"cam_turbid_{classifier_mode}"
    turbid_out = tmp_path / f"events_turbid_{classifier_mode}.jsonl"
    _write_camera_only_session(turbid_dir, anomaly="turbid")
    assert not (turbid_dir / "telemetry.jsonl").exists()

    rc_turbid = service_main(
        [
            "--replay",
            str(turbid_dir),
            "--speed",
            "0",
            "--out",
            str(turbid_out),
            "--camera-only",
            "--classifier",
            classifier_mode,
            "--classifier-model",
            str(MODEL_PATH),
            "--model-card",
            str(CARD_PATH),
            "--rules",
            str(ROOT / "configs" / "rules.yaml"),
            "--detector-config",
            str(ROOT / "configs" / "detector.yaml"),
            "--alarm-config",
            str(ROOT / "configs" / "alarm.yaml"),
        ]
    )
    assert rc_turbid == 0
    turbid_events = [
        Event.model_validate_json(line) for line in turbid_out.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert turbid_events
    assert any(ev.event_type is EventType.TURBID and "camera_turbid" in ev.signals for ev in turbid_events)


def test_service_camera_dropout_over_30s_continues_on_sensors(tmp_path: Path):
    session_dir = tmp_path / "cam_dropout"
    session_dir.mkdir()
    out_path = tmp_path / "events_dropout.jsonl"

    rng = np.random.default_rng(99)
    t0 = 1_700_000_000.0
    tel_lines: list[str] = []
    cam_lines: list[str] = []

    for seq, dt in enumerate(range(0, 241, 5), start=1):
        ts = t0 + dt
        is_step = dt >= 120
        ph = (6.0 if is_step else 7.2) + float(rng.normal(0.0, 0.005))
        ec = (520.0 if is_step else 400.0) + float(rng.normal(0.0, 1.5))
        tel_lines.append(
            Telemetry(
                node="post-1",
                ts=int(ts),
                seq=seq,
                ph=ph,
                ec_us_cm=ec,
                t_water_c=14.0,
                edge_state=EdgeState.ALARM if is_step else EdgeState.NORMAL,
                recv_ts=ts,
            ).model_dump_json()
        )
        # Камера передаёт только первые 60 с, затем пропадает на > 30 с (до конца сессии)
        if dt <= 60:
            cam_lines.append(
                CameraFeatures(
                    node="post-1",
                    recv_ts=ts + 0.1,
                    L=60.0,
                    a=0.5,
                    b=1.5,
                    dE=0.3,
                    turbidity=0.04,
                    foam_frac=0.002,
                    texture=12.0,
                    frame=f"frames/{seq:04d}.jpg",
                ).model_dump_json()
            )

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
    events = [Event.model_validate_json(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert events
    assert any(ev.event_type is EventType.ACID for ev in events)
    for ev in events:
        assert "turb" not in ev.signals
        assert not any(s.startswith("camera_") for s in ev.signals)


def test_ml_model_low_confidence_maps_to_unknown():
    ml_model = load_classifier(MODEL_PATH)
    pipe = NodePipeline(
        "post-1",
        load_mad_params(ROOT / "configs" / "detector.yaml"),
        AlarmConfig.from_yaml(ROOT / "configs" / "alarm.yaml"),
        RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml"),
        ml_model=ml_model,
        model_version="catboost-1",
    )

    # Искусственное сочетание (резкий скачок EC + падение pH + небольшой dE/turb) даёт < 0.5 уверенности
    t0 = 1_700_000_000.0
    for seq, dt in enumerate(range(0, 120, 5), start=1):
        ts = t0 + dt
        pipe.ingest_telemetry(Telemetry(node="post-1", ts=int(ts), seq=seq, ph=7.2, ec_us_cm=400.0, t_water_c=14.0, recv_ts=ts))
        pipe.ingest_camera(CameraFeatures(node="post-1", recv_ts=ts + 0.1, L=55, a=1, b=2, dE=0.2, turbidity=0.0, foam_frac=0.0, texture=10.0))
        pipe.step(ts, context=Context())

    emitted: list[Event] = []
    for seq, dt in enumerate(range(120, 190, 5), start=100):
        ts = t0 + dt
        pipe.ingest_telemetry(Telemetry(node="post-1", ts=int(ts), seq=seq, ph=6.0, ec_us_cm=520.0, t_water_c=14.0, recv_ts=ts))
        pipe.ingest_camera(CameraFeatures(node="post-1", recv_ts=ts + 0.1, L=55, a=1, b=2, dE=2.5, turbidity=0.05, foam_frac=0.0, texture=10.0))
        ev = pipe.step(ts, context=Context())
        if ev is not None:
            emitted.append(ev)

    assert emitted
    assert any(ev.level is not Level.GREEN and max(ev.proba.values()) < 0.5 and ev.event_type is EventType.UNKNOWN for ev in emitted)


def test_camera_color_spike_vs_step_consec_threshold(tmp_path: Path):
    # 1. Одиночный выброс dE=6.0 (и даже одиночный выброс dE=9.0 на 1 тик) не даёт сигнала camera_color
    pipe = NodePipeline(
        "cam-post",
        load_mad_params(ROOT / "configs" / "detector.yaml"),
        AlarmConfig.from_yaml(ROOT / "configs" / "alarm.yaml"),
        RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml"),
        camera_only=True,
    )
    t0 = 1_700_000_000.0
    events_spike: list[Event] = []
    for dt in range(0, 120, 5):
        ts = t0 + dt
        de_val = 6.0 if dt == 40 else (9.0 if dt == 75 else 0.5)
        pipe.ingest_camera(
            CameraFeatures(
                node="cam-post",
                recv_ts=ts,
                L=55.0,
                a=-1.0,
                b=0.8,
                dE=de_val,
                turbidity=0.0,
                foam_frac=0.0,
                texture=1.0,
            )
        )
        ev = pipe.step(ts, context=Context())
        if ev is not None:
            events_spike.append(ev)
        assert pipe._cam_consec["camera_color"] < 3
    assert events_spike == []
    assert pipe.alarm.level is Level.GREEN

    # 2. Ступенька до dE=9.0 (>= 3 тика подряд) даёт сигнал camera_color и EventType.COLOR
    events_step: list[Event] = []
    for dt in range(120, 160, 5):
        ts = t0 + dt
        pipe.ingest_camera(
            CameraFeatures(
                node="cam-post",
                recv_ts=ts,
                L=50.0,
                a=-0.5,
                b=2.0,
                dE=9.0,
                turbidity=0.0,
                foam_frac=0.0,
                texture=1.0,
            )
        )
        ev = pipe.step(ts, context=Context())
        if ev is not None:
            events_step.append(ev)

    assert events_step
    assert any(ev.level is Level.YELLOW and ev.event_type is EventType.COLOR and "camera_color" in ev.signals for ev in events_step)


def test_camera_turbid_threshold_008_and_label_from_schedule(tmp_path: Path):
    # 1. Порог turbid_delta_turbidity_min == 0.08: шум 0.03 молчит, 0.10 за >=3 тика срабатывает
    rcfg = RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml").cfg
    assert rcfg.turbid_delta_turbidity_min == pytest.approx(0.08)

    pipe = NodePipeline(
        "cam-turb",
        load_mad_params(ROOT / "configs" / "detector.yaml"),
        AlarmConfig.from_yaml(ROOT / "configs" / "alarm.yaml"),
        RuleClassifier(rcfg),
        camera_only=True,
    )
    t0 = 1_700_000_000.0
    for dt in range(0, 60, 5):
        ts = t0 + dt
        pipe.ingest_camera(
            CameraFeatures(
                node="cam-turb", recv_ts=ts, L=55.0, a=0.0, b=0.0,
                dE=0.5, turbidity=0.01, foam_frac=0.0, texture=1.0,
            )
        )
        assert pipe.step(ts, context=Context()) is None

    events_turb: list[Event] = []
    for dt in range(60, 100, 5):
        ts = t0 + dt
        pipe.ingest_camera(
            CameraFeatures(
                node="cam-turb", recv_ts=ts, L=55.0, a=0.0, b=0.0,
                dE=0.5, turbidity=0.11, foam_frac=0.0, texture=1.0,
            )
        )
        ev = pipe.step(ts, context=Context())
        if ev is not None:
            events_turb.append(ev)

    assert events_turb
    assert any(ev.level is Level.YELLOW and ev.event_type is EventType.TURBID and "camera_turbid" in ev.signals for ev in events_turb)

    # 2. scripts/label_from_schedule.py --auto на синтетической записи с шагом на t=66, 126, 184
    import importlib.util

    spec = importlib.util.spec_from_file_location("label_from_schedule", ROOT / "scripts" / "label_from_schedule.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    raw_cam = tmp_path / "raw_turbid.jsonl"
    rows = []
    for dt in range(0, 242, 2):
        tb = 0.01 if dt < 66 else (0.08 if dt < 126 else (0.32 if dt < 184 else 0.56))
        rows.append(
            CameraFeatures(
                node="post-1", recv_ts=t0 + dt, L=55.0, a=0.0, b=0.0,
                dE=0.5, turbidity=tb, turbidity_raw=tb, foam_frac=0.0, texture=1.0,
            ).model_dump_json()
        )
    raw_cam.write_text("\n".join(rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "sess_turbid"
    offsets, labels = mod.build_session(raw_cam, "turbid", [60.0, 120.0, 180.0], out_dir, auto=True)
    assert offsets == pytest.approx([66.0, 126.0, 184.0], abs=2.0)
    assert [r["cls"] for r in labels] == ["normal", "turbid", "turbid", "turbid"]
    assert [r["conc"] for r in labels] == [None, "conc1", "conc2", "conc3"]
    assert (out_dir / "camera.jsonl").exists() and (out_dir / "labels.jsonl").exists()


def test_service_photo_mode_camera_timeout_2x_photo_interval():
    pipe = NodePipeline(
        "post-1",
        load_mad_params(ROOT / "configs" / "detector.yaml"),
        AlarmConfig.from_yaml(ROOT / "configs" / "alarm.yaml"),
        RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml"),
        cam_stale_s=1200.0,
        photo_cam_stale_s=1200.0,
    )
    t0 = 1_700_000_000.0
    pipe.ingest_camera(
        CameraFeatures(
            node="post-1",
            recv_ts=t0,
            L=55.0,
            a=0.0,
            b=0.0,
            dE=0.3,
            turbidity=0.02,
            foam_frac=0.0,
            texture=1.0,
            capture="photo_scheduled",
        )
    )
    # Через 500 с (> 30 с, но < 2 * 600 с) камера НЕ считается пропавшей
    sample_500, fresh_cam_500, _ = pipe._detector_sample(t0 + 500.0)
    assert fresh_cam_500 is not None
    assert sample_500["turb"] == pytest.approx(0.02)

    # Через 1201 с (> 2 * 600 с) кадр устаревает
    sample_1201, fresh_cam_1201, _ = pipe._detector_sample(t0 + 1201.0)
    assert fresh_cam_1201 is None
    assert "turb" not in sample_1201
