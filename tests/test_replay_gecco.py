"""Тесты скрипта scripts/replay_gecco.py и интеграции с ThreadedBroker + RiverService."""
from __future__ import annotations

import importlib.util
import json
import re
import threading
import time
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt
import pytest

from riverml.alarm.levels import AlarmConfig
from riverml.detect.mad import MadDetector
from riverml.features.window import compute_ec25
from riverml.infra.broker import ThreadedBroker
from riverml.models.rules import RuleClassifier
from riverml.schemas import EdgeState, Event, Level, Telemetry
from riverml.service import RiverService, load_mad_params

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "replay_gecco.py"


def _load_replay_module():
    spec = importlib.util.spec_from_file_location("replay_gecco", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["replay_gecco"] = mod
    spec.loader.exec_module(mod)
    return mod


replay_gecco = _load_replay_module()


def test_cli_defaults():
    args = replay_gecco.build_parser().parse_args([])
    assert args.dataset == "gecco2019"
    assert args.event_index is None
    assert args.speed == pytest.approx(20.0)
    assert args.host == "localhost"
    assert args.port == 1883
    assert args.node == "post-1"
    assert args.max_minutes is None


def test_select_gecco_event_and_30min_background():
    win_df, info, _notice = replay_gecco.select_gecco_event(
        "gecco2019",
        external=ROOT / "data" / "external",
        detector_config=ROOT / "configs" / "detector.yaml",
    )
    assert 15 <= info.duration_min <= 40
    assert info.delta_ph_abs >= 0.10
    assert info.delta_ec_abs_us >= 20.0

    # Первые 30 точек — фон (label=False), далее сам инцидент (label=True) + хвост
    labels = win_df["label"].to_numpy(dtype=bool)
    assert len(labels) >= 30 + info.duration_min
    assert not labels[:30].any()
    assert labels[30 : 30 + info.duration_min].all()


def test_build_telemetry_stream_scaling_and_mad_detection():
    mad_params = load_mad_params(ROOT / "configs" / "detector.yaml")
    win_df, info, _ = replay_gecco.select_gecco_event(
        "gecco2019",
        external=ROOT / "data" / "external",
        detector_config=ROOT / "configs" / "detector.yaml",
    )
    messages = replay_gecco.build_telemetry_stream(
        win_df,
        info,
        node="post-1",
        start_ts=1_700_000_000.0,
        step_s=60.0,
        detector_params=mad_params,
    )
    assert len(messages) == len(win_df)

    # Каждая точка валидируется контрактом schemas.Telemetry
    validated = [Telemetry.model_validate(m.model_dump()) for m in messages]
    assert [m.seq for m in validated] == list(range(1, len(validated) + 1))
    assert all(m.node == "post-1" for m in validated)

    # Проводимость EC25 на 30-мин фоне масштабирована вокруг 400.0 мкСм/см
    bg_ec25 = [m.ec25_us_cm for m in validated[:30] if m.ec25_us_cm is not None]
    assert np.median(bg_ec25) == pytest.approx(400.0, abs=0.05)

    # Температурная компенсация ec_us_cm <-> ec25_us_cm и физичный масштаб pH / T
    for m in validated:
        assert m.ph is not None and 5.0 <= m.ph <= 10.5
        assert m.t_water_c is not None and 0.0 <= m.t_water_c <= 35.0
        assert m.ec_us_cm is not None and m.ec25_us_cm is not None
        assert compute_ec25(m.ec_us_cm, None, m.t_water_c) == pytest.approx(m.ec25_us_cm, rel=1e-2, abs=0.1)

    # MadDetector: 0 тревог на фоне и уверенное срабатывание за 1–3 мин события
    det = MadDetector(mad_params, ("ph", "ec", "t_water"))
    bg_alarms = 0
    first_ev_alarm_min = None
    for i, m in enumerate(validated):
        step = det.update({"ph": m.ph, "ec": m.ec25_us_cm, "t_water": m.t_water_c})
        if i < 30:
            if step.state is EdgeState.ALARM:
                bg_alarms += 1
        elif step.state is EdgeState.ALARM and first_ev_alarm_min is None:
            first_ev_alarm_min = i - 30 + 1

    assert bg_alarms == 0
    assert first_ev_alarm_min is not None and 1 <= first_ev_alarm_min <= 3


def test_replay_gecco_mqtt_integration_with_threaded_broker_and_service(tmp_path: Path, capsys):
    """Интеграция: фрагмент GECCO через ThreadedBroker + RiverService -> тревога на инциденте."""
    with ThreadedBroker("127.0.0.1", port=0) as broker:
        received_events: list[Event] = []
        sub_ready = threading.Event()
        svc_ready = threading.Event()
        got_alarm = threading.Event()

        mad_params = load_mad_params(ROOT / "configs" / "detector.yaml")
        alarm_cfg = AlarmConfig(yellow_signals=1, yellow_s=0.4, orange_signals=2, orange_s=0.8)
        service = RiverService(
            mad_params,
            alarm_cfg,
            RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml"),
            out_path=tmp_path / "events.jsonl",
        )

        watcher = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

        def on_watch_connect(c, _ud, _flags, rc, _props=None):
            if rc == 0:
                c.subscribe("water/post-1/event")
                sub_ready.set()

        def on_watch_msg(_c, _ud, msg):
            ev = Event.model_validate_json(msg.payload)
            received_events.append(ev)
            if ev.level in (Level.YELLOW, Level.ORANGE, Level.RED):
                got_alarm.set()

        watcher.on_connect = on_watch_connect
        watcher.on_message = on_watch_msg
        watcher.connect("127.0.0.1", broker.port)
        watcher.loop_start()

        svc_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

        def publish_event(ev: Event) -> None:
            svc_client.publish(f"water/{ev.node}/event", ev.model_dump_json(by_alias=True))

        service.publisher = publish_event

        def on_svc_connect(c, _ud, _flags, rc, _props=None):
            if rc == 0:
                c.subscribe("water/+/telemetry")
                svc_ready.set()

        def on_svc_msg(_c, _ud, msg):
            obj = json.loads(msg.payload)
            obj.pop("topic", None)
            service.ingest_telemetry(Telemetry.model_validate(obj))

        svc_client.on_connect = on_svc_connect
        svc_client.on_message = on_svc_msg
        svc_client.connect("127.0.0.1", broker.port)
        svc_client.loop_start()

        assert sub_ready.wait(5.0)
        assert svc_ready.wait(5.0)

        stop_ticks = threading.Event()

        def _tick_loop():
            while not stop_ticks.is_set() and not got_alarm.is_set():
                service.tick(time.time())
                time.sleep(0.2)

        tick_thread = threading.Thread(target=_tick_loop, daemon=True)
        tick_thread.start()

        try:
            t_start = time.time()
            # 30 мин фона + 10 мин события при speed=300 (0.2 с на 1 мин данных -> ~8 с)
            rc = replay_gecco.run_replay(
                dataset="gecco2019",
                speed=300.0,
                host="127.0.0.1",
                port=broker.port,
                node="post-1",
                max_minutes=40,
                tail_minutes=0,
                external=ROOT / "data" / "external",
                detector_config=ROOT / "configs" / "detector.yaml",
            )
            assert rc == 0
            assert got_alarm.wait(5.0), f"Тревога не сработала, события: {received_events}"
        finally:
            stop_ticks.set()
            tick_thread.join(timeout=2.0)
            svc_client.loop_stop()
            svc_client.disconnect()
            watcher.loop_stop()
            watcher.disconnect()

        captured = capsys.readouterr()
        assert re.search(r"реальное событие GECCO \d{4} #\d+, начало в данных \d{2}:\d{2}", captured.out)

        alerts = [e for e in received_events if e.level in (Level.YELLOW, Level.ORANGE, Level.RED)]
        assert alerts
        # Первая тревога должна появиться только после 30-мин фона (~6 с при speed=300)
        assert alerts[0].ts >= t_start + 5.5
        assert any(s in alerts[0].signals for s in ("ph", "ec"))


def test_safe_print_handles_cp1251_without_unicode_error():
    import io

    raw = io.BytesIO()
    cp1251_stream = io.TextIOWrapper(raw, encoding="cp1251")
    replay_gecco._safe_print("реальное событие GECCO 2018 #39, ΔpH +0.172, ΔEC -35.9", stream=cp1251_stream)
    cp1251_stream.flush()
    out = raw.getvalue().decode("cp1251")
    assert "GECCO 2018 #39" in out
