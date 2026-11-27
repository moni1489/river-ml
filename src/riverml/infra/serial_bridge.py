"""Мост USB Serial → MQTT для ESP32 (резервный канал, если не работает Wi-Fi)."""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from typing import Any

import serial
from serial.tools import list_ports

from riverml.schemas import Telemetry


def list_serial_ports() -> list[dict[str, str]]:
    """Возвращает список доступных COM/Serial-портов."""
    ports: list[dict[str, str]] = []
    for p in list_ports.comports():
        ports.append(
            {
                "device": str(p.device),
                "description": str(p.description or ""),
                "hwid": str(p.hwid or ""),
            }
        )
    return ports


def parse_telemetry_line(raw_line: str, now: float | None = None) -> Telemetry | None:
    """Парсит JSON-строку из Serial, валидирует Telemetry и ставит recv_ts.

    Битые/невалидные строки логируются в stderr и возвращают `None`.
    """
    text = raw_line.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        print(f"Предупреждение [serial_bridge]: битый JSON ({exc}): {text[:120]!r}", file=sys.stderr)
        return None

    if not isinstance(obj, dict):
        print(f"Предупреждение [serial_bridge]: ожидался JSON-объект, получено {type(obj).__name__}", file=sys.stderr)
        return None

    obj.pop("topic", None)
    obj["recv_ts"] = float(time.time() if now is None else now)

    try:
        return Telemetry.model_validate(obj)
    except Exception as exc:
        print(f"Предупреждение [serial_bridge]: ошибка валидации Telemetry ({exc}): {text[:120]!r}", file=sys.stderr)
        return None


def run_serial_bridge(
    port: str,
    *,
    baud: int = 115200,
    host: str = "localhost",
    mqtt_port: int = 1883,
    prefix: str = "water",
    max_messages: int | None = None,
) -> int:
    """Читает JSON-строки из Serial и публикует в `water/<node>/telemetry`."""
    import paho.mqtt.client as mqtt

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.reconnect_delay_set(1, 10)
    client.connect(host, int(mqtt_port))
    client.loop_start()

    stop = False

    def _sig(*_args: Any) -> None:
        nonlocal stop
        stop = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _sig)
        except (ValueError, OSError):
            pass

    published = 0
    ser = serial.Serial(port, int(baud), timeout=1.0)
    print(f"Serial-мост запущен: {port}@{baud} → mqtt://{host}:{mqtt_port}/{prefix}/<node>/telemetry", file=sys.stderr)

    try:
        while not stop:
            raw_bytes = ser.readline()
            if not raw_bytes:
                continue
            line = raw_bytes.decode("utf-8", errors="replace")
            tel = parse_telemetry_line(line)
            if tel is None:
                continue
            topic = f"{prefix}/{tel.node}/telemetry"
            client.publish(topic, tel.model_dump_json())
            published += 1
            if max_messages is not None and published >= max_messages:
                break
    finally:
        ser.close()
        client.loop_stop()
        client.disconnect()

    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m riverml.infra.serial_bridge", description="Мост USB Serial → MQTT")
    ap.add_argument("--list", action="store_true", help="Показать доступные COM-порты и выйти")
    ap.add_argument("--port", default=None, help="COM-порт ESP32 (например COM5)")
    ap.add_argument("--baud", type=int, default=115200, help="Скорость Serial (по умолчанию 115200)")
    ap.add_argument("--host", default="localhost", help="MQTT-брокер (по умолчанию localhost)")
    ap.add_argument("--mqtt-port", type=int, default=1883, help="Порт MQTT-брокера (по умолчанию 1883)")
    ap.add_argument("--prefix", default="water", help="Префикс MQTT-топика (по умолчанию water)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        ports = list_serial_ports()
        if not ports:
            print("COM-порты не найдены.")
        else:
            for p in ports:
                print(f"{p['device']}: {p['description']} [{p['hwid']}]")
        return 0

    if not args.port:
        print("Ошибка: укажите --port (или --list для списка портов).", file=sys.stderr)
        return 2

    return run_serial_bridge(
        args.port,
        baud=args.baud,
        host=args.host,
        mqtt_port=args.mqtt_port,
        prefix=args.prefix,
    )


if __name__ == "__main__":
    raise SystemExit(main())
