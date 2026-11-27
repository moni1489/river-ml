"""Встроенный MQTT-брокер на базе amqtt (слушает 0.0.0.0 для ESP32 в локальной сети)."""
from __future__ import annotations

import argparse
import asyncio
import signal
import socket
import sys
import threading
from typing import Any

from amqtt.broker import Broker


def find_free_port(host: str = "127.0.0.1") -> int:
    """Возвращает свободный локальный TCP-порт."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def get_local_ips() -> list[str]:
    """Определяет локальные IPv4-адреса ноутбука в LAN/Wi-Fi."""
    ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            primary = s.getsockname()[0]
            if primary and not primary.startswith("127."):
                ips.append(primary)
    except OSError:
        pass

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, family=socket.AF_INET):
            ip = str(info[4][0])
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass

    return ips or ["127.0.0.1"]


def build_broker_config(host: str = "0.0.0.0", port: int = 1883) -> dict[str, Any]:
    """Конфигурация amqtt Broker с анонимным доступом для локального стенда."""
    return {
        "listeners": {
            "default": {
                "type": "tcp",
                "bind": f"{host}:{int(port)}",
            }
        },
        "plugins": {
            "amqtt.plugins.authentication.AnonymousAuthPlugin": {
                "allow_anonymous": True,
            }
        },
    }


class ThreadedBroker:
    """Фоновый MQTT-брокер в отдельном потоке (удобно для тестов и автозапуска)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.host = host
        self.port = find_free_port(host) if port == 0 else int(port)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._broker: Broker | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop_event: asyncio.Event | None = None
        self._exc: BaseException | None = None

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._stop_event = asyncio.Event()

        async def _serve() -> None:
            broker = Broker(config=build_broker_config(self.host, self.port), loop=loop)
            self._broker = broker
            try:
                await broker.start()
            except BaseException as exc:
                self._exc = exc
                self._ready.set()
                return
            self._ready.set()
            assert self._stop_event is not None
            await self._stop_event.wait()
            await broker.shutdown()

        try:
            loop.run_until_complete(_serve())
        finally:
            loop.close()

    def start(self, timeout_s: float = 10.0) -> ThreadedBroker:
        if self._thread is not None:
            return self
        self._thread = threading.Thread(target=self._run_loop, name="riverml-amqtt-broker", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout_s):
            raise TimeoutError("Таймаут запуска локального MQTT-брокера")
        if self._exc is not None:
            raise RuntimeError(f"Ошибка запуска брокера: {self._exc}") from self._exc
        return self

    def stop(self, timeout_s: float = 10.0) -> None:
        if self._loop is not None and self._stop_event is not None:
            self._loop.call_soon_threadsafe(self._stop_event.set)
        if self._thread is not None:
            self._thread.join(timeout_s)
            self._thread = None

    def __enter__(self) -> ThreadedBroker:
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.stop()


async def _serve_forever(host: str, port: int) -> None:
    broker = Broker(config=build_broker_config(host, port))
    await broker.start()

    lan_ips = get_local_ips()
    print(f"MQTT-брокер запущен на {host}:{port}", flush=True)
    print(f"Локальный IP ноутбука для ESP32: {', '.join(lan_ips)} (порт {port})", flush=True)
    print("Нажмите Ctrl+C для остановки.", flush=True)

    stop_event = asyncio.Event()

    def _request_stop(*_args) -> None:
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _request_stop)
        except (ValueError, OSError):
            pass

    try:
        while not stop_event.is_set():
            await asyncio.sleep(0.5)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await broker.shutdown()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m riverml.infra.broker", description="Локальный MQTT-брокер (amqtt)")
    ap.add_argument("--host", default="0.0.0.0", help="Интерфейс прослушивания (по умолчанию 0.0.0.0)")
    ap.add_argument("--port", type=int, default=1883, help="TCP-порт брокера (по умолчанию 1883)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        asyncio.run(_serve_forever(args.host, args.port))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
