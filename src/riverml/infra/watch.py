"""Утилита наблюдения за событиями в MQTT (`water/post-1/event` / `water/+/event`)."""
from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from datetime import datetime, timezone
from typing import Any


def format_event_line(topic: str, payload: bytes | str) -> str:
    """Форматирует сообщение из MQTT-топика событий в читаемую строку."""
    text = payload.decode("utf-8", errors="replace") if isinstance(payload, (bytes, bytearray)) else str(payload)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return f"[{topic}] {text}"
    ts_val = obj.get("ts")
    ts_str = (
        datetime.fromtimestamp(float(ts_val), tz=timezone.utc).strftime("%H:%M:%S")
        if isinstance(ts_val, (int, float))
        else "?"
    )
    ev_type = obj.get("event_type")
    proba = obj.get("proba")
    prob_val: float | None = None
    if isinstance(proba, dict) and proba:
        if isinstance(ev_type, str) and isinstance(proba.get(ev_type), (int, float)):
            prob_val = float(proba[ev_type])
        else:
            nums = [float(v) for v in proba.values() if isinstance(v, (int, float))]
            if nums:
                prob_val = max(nums)
    prob_str = f"{prob_val:.2f}" if prob_val is not None else "-"
    return (
        f"[{ts_str} UTC] {topic} | level={obj.get('level')} | type={ev_type} | p={prob_str} "
        f"| signals={obj.get('signals')} | dur={obj.get('duration_s')}s"
    )


def watch_events(
    *,
    host: str = "localhost",
    port: int = 1883,
    topic: str = "water/+/event",
    count: int | None = None,
    raw: bool = False,
) -> int:
    """Подписывается на топик событий и печатает поступающие Event в stdout."""
    import paho.mqtt.client as mqtt

    stop = threading.Event()
    seen = 0
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    def on_connect(c, _ud, _flags, rc, _props=None):
        if rc == 0:
            c.subscribe(topic)
            print(f"Подписан на {topic} ({host}:{port})...", file=sys.stderr, flush=True)
        else:
            print(f"Ошибка подключения MQTT rc={rc}", file=sys.stderr, flush=True)

    def on_message(_c, _ud, msg):
        nonlocal seen
        if raw:
            print(msg.payload.decode("utf-8", errors="replace"), flush=True)
        else:
            print(format_event_line(msg.topic, msg.payload), flush=True)
        seen += 1
        if count is not None and seen >= count:
            stop.set()

    client.on_connect = on_connect
    client.on_message = on_message
    client.reconnect_delay_set(1, 10)
    client.connect_async(host, int(port))
    client.loop_start()

    def _sig(*_args: Any) -> None:
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _sig)
        except (ValueError, OSError):
            pass

    try:
        while not stop.wait(0.2):
            pass
    finally:
        client.loop_stop()
        client.disconnect()
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m riverml.infra.watch", description="Просмотр событий в MQTT")
    ap.add_argument("--host", default="localhost", help="MQTT-брокер (по умолчанию localhost)")
    ap.add_argument("--port", type=int, default=1883, help="Порт MQTT-брокера (по умолчанию 1883)")
    ap.add_argument("--topic", default="water/+/event", help="Топик событий (по умолчанию water/+/event)")
    ap.add_argument("--count", type=int, default=None, help="Выйти после получения N событий")
    ap.add_argument("--raw", action="store_true", help="Печатать сырой JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return watch_events(
        host=args.host,
        port=args.port,
        topic=args.topic,
        count=args.count,
        raw=args.raw,
    )


if __name__ == "__main__":
    raise SystemExit(main())
