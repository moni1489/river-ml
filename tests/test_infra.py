"""Тесты локальной инфраструктуры: amqtt-брокер, serial_bridge, fake_post, watch и связка с service."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt
import pytest

from riverml.alarm.levels import AlarmConfig
from riverml.infra.broker import ThreadedBroker, build_broker_config, get_local_ips
from riverml.infra.fake_post import FakePostGenerator, run_fake_post
from riverml.infra.serial_bridge import list_serial_ports, main as serial_main, parse_telemetry_line
from riverml.infra.watch import build_parser as watch_build_parser, format_event_line
from riverml.models.rules import RuleClassifier
from riverml.schemas import CameraFeatures, EdgeState, Event, EventType, Level, Telemetry
from riverml.service import RiverService, load_mad_params

ROOT = Path(__file__).resolve().parents[1]


def test_broker_config_and_local_ips():
    ips = get_local_ips()
    assert ips and all(isinstance(ip, str) and "." in ip for ip in ips)
    cfg = build_broker_config("0.0.0.0", 1883)
    assert cfg["listeners"]["default"]["bind"] == "0.0.0.0:1883"
    assert cfg["plugins"]["amqtt.plugins.authentication.AnonymousAuthPlugin"]["allow_anonymous"] is True


def test_serial_bridge_parse_adds_recv_ts_and_skips_bad_lines(capsys):
    valid = '{"node":"post-1","ts":1700000000,"seq":7,"ph":7.15,"ec_us_cm":410.0,"t_water_c":14.2}'
    tel = parse_telemetry_line(valid, now=1700000123.5)
    assert tel is not None
    assert tel.node == "post-1"
    assert tel.seq == 7
    assert tel.recv_ts == pytest.approx(1700000123.5)

    assert parse_telemetry_line("   ") is None
    assert parse_telemetry_line("{broken json") is None
    assert parse_telemetry_line('{"node":"post-1"}') is None  # нет обязательных ts, seq
    err = capsys.readouterr().err
    assert "битый JSON" in err
    assert "ошибка валидации" in err

    assert isinstance(list_serial_ports(), list)
    assert serial_main(["--list"]) == 0


@pytest.mark.parametrize("event_kind", ["acid", "alkali", "salt", "warm"])
def test_fake_post_generator_events(event_kind: str):
    t0 = 1_700_000_000.0
    gen = FakePostGenerator(node="post-1", event=event_kind, at_s=60.0, seed=1, start_ts=t0)
    norm = gen.next_sample(t0 + 10.0)
    assert norm.edge_state is EdgeState.NORMAL
    assert 7.0 < (norm.ph or 0.0) < 7.4

    anom = gen.next_sample(t0 + 65.0)
    assert anom.edge_state is EdgeState.ALARM
    if event_kind == "acid":
        assert anom.ph < norm.ph - 0.8
    elif event_kind == "alkali":
        assert anom.ph > norm.ph + 0.8
    elif event_kind == "salt":
        assert anom.ec25_us_cm > norm.ec25_us_cm + 200.0
    elif event_kind == "warm":
        assert anom.t_water_c > norm.t_water_c + 4.0


def test_broker_fake_post_acid_and_service_emits_event(tmp_path: Path):
    """Интеграция: встроенный брокер amqtt + fake_post --event acid + RiverService → Event acid (>= yellow)."""
    with ThreadedBroker("127.0.0.1", port=0) as broker:
        received_events: list[Event] = []
        sub_ready = threading.Event()
        svc_ready = threading.Event()
        got_acid = threading.Event()

        mad_params = load_mad_params(ROOT / "configs" / "detector.yaml")
        # Ускоренный гистерезис для быстрого теста, правила и детектор — реальные
        alarm_cfg = AlarmConfig(yellow_signals=1, yellow_s=1.0, orange_signals=2, orange_s=2.0)
        service = RiverService(
            mad_params,
            alarm_cfg,
            RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml"),
            out_path=tmp_path / "events.jsonl",
        )

        # Подписчик-наблюдатель (аналог riverml.infra.watch)
        watcher = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

        def on_watch_connect(c, _ud, _flags, rc, _props=None):
            if rc == 0:
                c.subscribe("water/post-1/event")
                sub_ready.set()

        def on_watch_msg(_c, _ud, msg):
            ev = Event.model_validate_json(msg.payload)
            received_events.append(ev)
            line = format_event_line(msg.topic, msg.payload)
            assert "p=" in line
            assert "acid" in line or ev.event_type is EventType.NORMAL
            if ev.event_type is EventType.ACID:
                got_acid.set()

        assert watch_build_parser().parse_args([]).topic == "water/+/event"

        watcher.on_connect = on_watch_connect
        watcher.on_message = on_watch_msg
        watcher.connect("127.0.0.1", broker.port)
        watcher.loop_start()

        # Клиент сервиса (подписка на water/+/telemetry и публикация в water/<node>/event)
        svc_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

        def publish_event(ev: Event) -> None:
            svc_client.publish(f"water/{ev.node}/event", ev.model_dump_json(by_alias=True))

        service.publisher = publish_event

        def on_svc_connect(c, _ud, _flags, rc, _props=None):
            if rc == 0:
                c.subscribe("water/+/telemetry")
                c.subscribe("water/+/camera")
                svc_ready.set()

        def on_svc_msg(_c, _ud, msg):
            obj = json.loads(msg.payload)
            obj.pop("topic", None)
            if msg.topic.endswith("/telemetry"):
                service.ingest_telemetry(Telemetry.model_validate(obj))
            elif msg.topic.endswith("/camera"):
                service.ingest_camera(CameraFeatures.model_validate(obj))

        svc_client.on_connect = on_svc_connect
        svc_client.on_message = on_svc_msg
        svc_client.connect("127.0.0.1", broker.port)
        svc_client.loop_start()

        assert sub_ready.wait(5.0)
        assert svc_ready.wait(5.0)

        # Запускаем fake_post в потоке: 4.5 с нормы (при тике 0.25 с это ~18 замеров > прогрева 15), затем ступенька acid
        post_thread = threading.Thread(
            target=run_fake_post,
            kwargs={
                "host": "127.0.0.1",
                "port": broker.port,
                "node": "post-1",
                "event": "acid",
                "at_s": 4.5,
                "rate_hz": 10.0,
                "duration_s": 9.0,
            },
            daemon=True,
        )
        post_thread.start()

        stop_ticks = threading.Event()

        def _tick_loop():
            while not stop_ticks.is_set() and not got_acid.is_set():
                service.tick(time.time())
                time.sleep(0.25)

        tick_thread = threading.Thread(target=_tick_loop, daemon=True)
        tick_thread.start()

        try:
            assert got_acid.wait(10.0), f"Событие acid не получено за 10 с, получено: {received_events}"
        finally:
            stop_ticks.set()
            post_thread.join(timeout=3.0)
            tick_thread.join(timeout=2.0)
            svc_client.loop_stop()
            svc_client.disconnect()
            watcher.loop_stop()
            watcher.disconnect()

        acid_events = [e for e in received_events if e.event_type is EventType.ACID]
        assert acid_events
        assert any(e.level in (Level.YELLOW, Level.ORANGE, Level.RED) for e in acid_events)
        assert (tmp_path / "events.jsonl").exists()
