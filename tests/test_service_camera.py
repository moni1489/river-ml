"""Тесты ML-классификатора, сигналов камеры, пропадания камеры и режима --camera-only."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from riverml.alarm.levels import AlarmConfig
from riverml.features.window import FeatureWindow
from riverml.models.classifier import CLASS_NAMES, load_classifier
from riverml.models.rules import RuleClassifier
from riverml.schemas import CameraFeatures, Context, EdgeState, Event, EventType, Level, Telemetry
from riverml.service import NodePipeline, RiverService, load_mad_params, main as service_main, run_replay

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


@pytest.mark.parametrize(
    ("anomaly", "expected_type", "expected_signal"),
    [
        ("color", EventType.COLOR, "camera_color"),
        ("turbid", EventType.TURBID, "camera_turbid"),
    ],
)
def test_photo_burst_three_frames_in_single_tick(
    anomaly: str,
    expected_type: EventType,
    expected_signal: str,
):
    pipe = NodePipeline(
        "cam-burst",
        load_mad_params(ROOT / "configs" / "detector.yaml"),
        AlarmConfig.from_yaml(ROOT / "configs" / "alarm.yaml"),
        RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml"),
        cam_stale_s=1200.0,
        photo_cam_stale_s=1200.0,
        camera_only=True,
    )
    t0 = 1_700_000_000.0

    # Нормальные плановые снимки для прогрева базы
    for dt in (0.0, 60.0):
        pipe.ingest_camera(
            CameraFeatures(
                node="cam-burst",
                recv_ts=t0 + dt,
                L=55.0,
                a=0.0,
                b=0.0,
                dE=0.3,
                turbidity=0.01,
                foam_frac=0.0,
                texture=1.0,
                capture="photo_scheduled",
            )
        )
        assert pipe.step(t0 + dt, context=Context()) is None

    # Одиночный выброс в серии (1 из 3 кадров выше порога) НЕ должен срабатывать
    for off, val in ((0.0, 0.4), (2.0, 0.5), (4.0, 9.0)):
        pipe.ingest_camera(
            CameraFeatures(
                node="cam-burst",
                recv_ts=t0 + 70.0 + off,
                L=55.0,
                a=0.0,
                b=0.0,
                dE=val if anomaly == "color" else 0.4,
                turbidity=(0.25 if val > 6.0 else 0.01) if anomaly == "turbid" else 0.01,
                foam_frac=0.0,
                texture=1.0,
                capture="photo_burst",
            )
        )
    assert pipe.step(t0 + 75.0, context=Context()) is None
    assert pipe._cam_active[expected_signal] is False

    # Следующий нормальный плановый снимок сбрасывает счётчик
    pipe.ingest_camera(
        CameraFeatures(
            node="cam-burst",
            recv_ts=t0 + 120.0,
            L=55.0,
            a=0.0,
            b=0.0,
            dE=0.3,
            turbidity=0.01,
            foam_frac=0.0,
            texture=1.0,
            capture="photo_scheduled",
        )
    )
    assert pipe.step(t0 + 120.0, context=Context()) is None

    # Серия из 3 burst-кадров, пришедших за один 5-с интервал (t=130, 132, 134 -> step 135)
    for off in (0.0, 2.0, 4.0):
        pipe.ingest_camera(
            CameraFeatures(
                node="cam-burst",
                recv_ts=t0 + 130.0 + off,
                L=55.0,
                a=0.0,
                b=0.0,
                dE=10.0 if anomaly == "color" else 0.5,
                turbidity=0.30 if anomaly == "turbid" else 0.01,
                foam_frac=0.0,
                texture=1.0,
                capture="photo_burst",
            )
        )
    assert pipe.step(t0 + 135.0, context=Context()) is None
    assert pipe._cam_consec[expected_signal] >= 3
    assert pipe._cam_active[expected_signal] is True

    # На промежуточных 5-с тиках сигнал удерживается до enter_s=10 (t=145 -> YELLOW)
    assert pipe.step(t0 + 140.0, context=Context()) is None
    ev = pipe.step(t0 + 145.0, context=Context())
    assert ev is not None
    assert ev.level is Level.YELLOW
    assert ev.event_type is expected_type
    assert expected_signal in ev.signals


def test_photo_scheduled_consec_2_and_feature_window_last_n():
    # 1. FeatureWindow в photo-режиме берёт последние N снимков и базу из нормальных снимков
    # даже при интервале 600 с (много больше feature_s=60 и baseline_s=120)
    fw = FeatureWindow(buffer_s=300.0, feature_s=60.0, baseline_s=120.0, photo_window_n=4, photo_baseline_n=4)
    t0 = 1_700_000_000.0
    for idx, dt in enumerate((0.0, 600.0, 1200.0)):
        fw.push_camera(
            CameraFeatures(
                node="cam-sched",
                recv_ts=t0 + dt,
                L=55.0,
                a=0.0,
                b=0.0,
                dE=0.2 + 0.1 * idx,
                turbidity=0.01 + 0.01 * idx,
                foam_frac=0.0,
                texture=1.0,
                capture="photo_scheduled",
                frame=f"frames/s_{idx}.jpg",
            )
        )
        wf_norm = fw.compute(t0 + dt, state=EdgeState.NORMAL)
    assert not wf_norm.frozen
    assert wf_norm.baseline["dE"] == pytest.approx(0.3)
    assert wf_norm.baseline["turbidity"] == pytest.approx(0.02)

    # Аномальный плановый снимок на t=1800 (через 600 с после предыдущего) -> база не пуста и заморожена
    fw.push_camera(
        CameraFeatures(
            node="cam-sched",
            recv_ts=t0 + 1800.0,
            L=50.0,
            a=1.0,
            b=2.0,
            dE=12.3,
            turbidity=0.02,
            foam_frac=0.0,
            texture=1.0,
            capture="photo_scheduled",
            frame="frames/s_3.jpg",
        )
    )
    wf_anom = fw.compute(t0 + 1805.0, state=EdgeState.SUSPECT)
    assert wf_anom.frozen
    assert wf_anom.baseline["dE"] == pytest.approx(0.3)
    assert wf_anom.current["dE"] == pytest.approx(12.3)
    assert wf_anom.delta["dE"] == pytest.approx(12.0)
    assert wf_anom.slope["dE"] is not None and wf_anom.slope["dE"] > 0.0
    assert wf_anom.latest_frame == "frames/s_3.jpg"

    # 2. В NodePipeline 1 плановый снимок выше порога не даёт сигнал даже при 5-с тиках между снимками;
    # 2-й последовательный плановый снимок активирует сигнал ровно на 2-м снимке
    pipe = NodePipeline(
        "cam-sched",
        load_mad_params(ROOT / "configs" / "detector.yaml"),
        AlarmConfig.from_yaml(ROOT / "configs" / "alarm.yaml"),
        RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml"),
        cam_stale_s=1200.0,
        photo_cam_stale_s=1200.0,
        camera_only=True,
    )
    pipe.ingest_camera(
        CameraFeatures(
            node="cam-sched", recv_ts=t0, L=55.0, a=0.0, b=0.0,
            dE=0.3, turbidity=0.01, foam_frac=0.0, texture=1.0, capture="photo_scheduled",
        )
    )
    assert pipe.step(t0, context=Context()) is None

    # 1-й аномальный плановый снимок на t=600
    pipe.ingest_camera(
        CameraFeatures(
            node="cam-sched", recv_ts=t0 + 600.0, L=50.0, a=1.0, b=2.0,
            dE=10.0, turbidity=0.01, foam_frac=0.0, texture=1.0, capture="photo_scheduled",
        )
    )
    for dt in range(600, 660, 5):
        assert pipe.step(t0 + dt, context=Context()) is None
        assert pipe._cam_consec["camera_color"] == 1
        assert pipe._cam_active["camera_color"] is False

    # 2-й аномальный плановый снимок на t=1200 -> сигнал сразу активен, через enter_s=10 -> YELLOW
    pipe.ingest_camera(
        CameraFeatures(
            node="cam-sched", recv_ts=t0 + 1200.0, L=50.0, a=1.0, b=2.0,
            dE=11.0, turbidity=0.01, foam_frac=0.0, texture=1.0, capture="photo_scheduled",
        )
    )
    assert pipe.step(t0 + 1200.0, context=Context()) is None
    assert pipe._cam_consec["camera_color"] == 2
    assert pipe._cam_active["camera_color"] is True

    assert pipe.step(t0 + 1205.0, context=Context()) is None
    ev = pipe.step(t0 + 1210.0, context=Context())
    assert ev is not None
    assert ev.level is Level.YELLOW
    assert ev.event_type is EventType.COLOR
    assert "camera_color" in ev.signals


def test_photo_mode_e2e_real_tea_and_turbid(tmp_path: Path):
    def _build_photo_rows(rows: list[dict], labels: list[dict]) -> list[dict]:
        t0 = float(rows[0]["recv_ts"])
        selected: dict[int, dict] = {}

        def nearest_idx(target_ts: float) -> int:
            return min(range(len(rows)), key=lambda i: abs(float(rows[i]["recv_ts"]) - target_ts))

        for dt in (0.0, 60.0, 120.0, 180.0, 240.0):
            idx = nearest_idx(t0 + dt)
            rec = dict(rows[idx])
            rec["capture"] = "photo_scheduled"
            selected[idx] = rec

        for lb in labels:
            if lb.get("conc") in ("conc1", "conc2"):
                dose_ts = float(lb["t0"])
                for off in (0.0, 2.0, 4.0):
                    idx = nearest_idx(dose_ts + off)
                    rec = dict(rows[idx])
                    rec["capture"] = "photo_burst"
                    selected[idx] = rec

        return [selected[i] for i in sorted(selected)]

    mad = load_mad_params(ROOT / "configs" / "detector.yaml")
    alarm = AlarmConfig.from_yaml(ROOT / "configs" / "alarm.yaml")
    clf = RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml")
    ml = load_classifier(MODEL_PATH)

    for name, expected_type, expected_sig in (
        ("tea", EventType.COLOR, "camera_color"),
        ("turbid", EventType.TURBID, "camera_turbid"),
    ):
        data_file = ROOT / "data" / f"{name}.jsonl"
        labels_file = ROOT / "data" / "sessions_real" / name / "labels.jsonl"
        if data_file.exists() and labels_file.exists():
            rows = [json.loads(line) for line in data_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            labels = [json.loads(line) for line in labels_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            t0 = 1_700_000_000.0
            rows = [
                CameraFeatures(
                    node="post-1",
                    recv_ts=t0 + dt,
                    L=55.0,
                    a=0.0,
                    b=0.0,
                    dE=10.0 if (name == "tea" and dt >= 134) else 0.5,
                    turbidity=0.30 if (name == "turbid" and dt >= 124) else 0.01,
                    foam_frac=0.0,
                    texture=1.0,
                ).model_dump()
                for dt in range(0, 242, 2)
            ]
            labels = [
                {"t0": t0 + 134.0, "t1": t0 + 192.0, "cls": expected_type.value, "conc": "conc1"}
                if name == "tea"
                else {"t0": t0 + 124.0, "t1": t0 + 186.0, "cls": expected_type.value, "conc": "conc2"}
            ]

        photo_rows = _build_photo_rows(rows, labels)
        sdir = tmp_path / f"photo_{name}"
        sdir.mkdir()
        (sdir / "camera.jsonl").write_text(
            "\n".join(json.dumps(r) for r in photo_rows) + "\n",
            encoding="utf-8",
        )
        svc = RiverService(
            mad,
            alarm,
            clf,
            out_path=tmp_path / f"events_{name}.jsonl",
            cam_stale_s=1200.0,
            photo_cam_stale_s=1200.0,
            ml_model=ml,
            model_version="catboost-1",
            camera_only=True,
        )
        events = run_replay(sdir, svc, speed=0.0)
        assert events, f"Ожидались события в photo-режиме для {name}"
        first_ev = events[0]
        assert first_ev.level is Level.YELLOW
        assert first_ev.event_type is expected_type
        assert expected_sig in first_ev.signals
        if name == "turbid":
            assert all("camera_color" not in ev.signals for ev in events)
