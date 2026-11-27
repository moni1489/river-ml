"""Эмулятор поста ESP32: публикует телеметрию 1 Гц в `water/<node>/telemetry`."""
from __future__ import annotations

import argparse
import signal
import sys
import time
from typing import Any

import numpy as np

from riverml.schemas import EdgeState, Telemetry

EVENT_CHOICES: tuple[str, ...] = ("none", "acid", "alkali", "salt", "warm")


class FakePostGenerator:
    """Генератор потока Telemetry (1 Гц) с реалистичным шумом и ступенькой сброса."""

    def __init__(
        self,
        *,
        node: str = "post-1",
        event: str = "none",
        at_s: float = 60.0,
        seed: int = 42,
        start_ts: float | None = None,
    ) -> None:
        if event not in EVENT_CHOICES:
            raise ValueError(f"неизвестный тип события {event!r}, допустимо: {EVENT_CHOICES}")
        self.node = node
        self.event = event
        self.at_s = float(at_s)
        self.rng = np.random.default_rng(seed)
        self.start_ts = float(time.time() if start_ts is None else start_ts)
        self.seq = 0

    def next_sample(self, now: float | None = None) -> Telemetry:
        t = float(time.time() if now is None else now)
        elapsed = t - self.start_ts
        self.seq += 1

        ph = 7.20 + float(self.rng.normal(0.0, 0.01))
        ec25 = 400.0 + float(self.rng.normal(0.0, 1.5))
        t_water = 14.0 + float(self.rng.normal(0.0, 0.02))
        light_raw = int(round(1500.0 + float(self.rng.normal(0.0, 20.0))))
        edge_state = EdgeState.NORMAL

        if self.event != "none" and elapsed >= self.at_s:
            edge_state = EdgeState.ALARM
            if self.event == "acid":
                ph -= 1.2
                ec25 += 120.0
            elif self.event == "alkali":
                ph += 1.2
                ec25 += 120.0
            elif self.event == "salt":
                ec25 += 250.0
            elif self.event == "warm":
                t_water += 5.0

        ec_us = ec25 * (1.0 + 0.02 * (t_water - 25.0))
        return Telemetry(
            node=self.node,
            ts=int(t),
            seq=self.seq,
            ph=round(ph, 4),
            ec_us_cm=round(ec_us, 2),
            ec25_us_cm=round(ec25, 2),
            t_water_c=round(t_water, 3),
            light_raw=max(0, light_raw),
            edge_state=edge_state,
        )


def run_fake_post(
    *,
    host: str = "localhost",
    port: int = 1883,
    node: str = "post-1",
    event: str = "none",
    at_s: float = 60.0,
    rate_hz: float = 1.0,
    duration_s: float | None = None,
    prefix: str = "water",
    seed: int = 42,
    verbose: bool = False,
) -> int:
    """Публикует телеметрию эмулятора ESP32 в MQTT-топик `water/<node>/telemetry`."""
    import paho.mqtt.client as mqtt

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.reconnect_delay_set(1, 10)
    client.connect(host, int(port))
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

    t0 = time.time()
    gen = FakePostGenerator(node=node, event=event, at_s=at_s, seed=seed, start_ts=t0)
    topic = f"{prefix}/{node}/telemetry"
    period = 1.0 / max(0.05, float(rate_hz))
    print(f"Эмулятор ESP32 запущен: {topic} @ {rate_hz:g} Гц (event={event}, at={at_s}s)", file=sys.stderr)

    try:
        while not stop:
            now = time.time()
            if duration_s is not None and (now - t0) > float(duration_s):
                break
            tel = gen.next_sample(now)
            payload = tel.model_dump_json(exclude={"recv_ts"})
            client.publish(topic, payload)
            if verbose:
                print(payload, flush=True)
            time.sleep(period)
    finally:
        client.loop_stop()
        client.disconnect()

    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m riverml.infra.fake_post", description="Эмулятор телеметрии ESP32 (1 Гц)")
    ap.add_argument("--host", default="localhost", help="MQTT-брокер (по умолчанию localhost)")
    ap.add_argument("--port", type=int, default=1883, help="Порт MQTT-брокера (по умолчанию 1883)")
    ap.add_argument("--node", default="post-1", help="Имя поста (по умолчанию post-1)")
    ap.add_argument("--event", choices=EVENT_CHOICES, default="none", help="Симулируемый сброс")
    ap.add_argument("--at", type=float, default=60.0, help="Задержка до ступеньки сброса, с (по умолчанию 60)")
    ap.add_argument("--rate", type=float, default=1.0, help="Частота публикации, Гц (по умолчанию 1.0)")
    ap.add_argument("--duration", type=float, default=None, help="Длительность работы, с (по умолчанию бесконечно)")
    ap.add_argument("--prefix", default="water", help="Префикс топика (по умолчанию water)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verbose", action="store_true", help="Печатать отправляемые JSON-сообщения")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_fake_post(
        host=args.host,
        port=args.port,
        node=args.node,
        event=args.event,
        at_s=args.at,
        rate_hz=args.rate,
        duration_s=args.duration,
        prefix=args.prefix,
        seed=args.seed,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    raise SystemExit(main())
