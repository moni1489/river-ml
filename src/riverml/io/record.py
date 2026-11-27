"""Запись сессий и разметка.

record: MQTT water/+/telemetry и water/+/camera → data/sessions/<sid>/{telemetry,camera}.jsonl.
Каждой строке ставится recv_ts — склейка датчиков и камеры идёт только по нему.

label: start/stop пишут интервалы в labels.jsonl текущей сессии (data/sessions/.current).
"""
from __future__ import annotations

import json
import signal
import sys
import time
from pathlib import Path

SESSIONS = Path("data/sessions")
CURRENT = SESSIONS / ".current"


def _session_dir(sid: str | None = None) -> Path:
    if sid is None:
        if not CURRENT.exists():
            raise FileNotFoundError("нет активной сессии — запусти `make record`")
        sid = CURRENT.read_text().strip()
    d = SESSIONS / sid
    d.mkdir(parents=True, exist_ok=True)
    return d


def record(session: str, host: str = "localhost", port: int = 1883, prefix: str = "water") -> None:
    import paho.mqtt.client as mqtt

    d = _session_dir(session)
    CURRENT.write_text(session)
    files = {kind: (d / f"{kind}.jsonl").open("a", buffering=1) for kind in ("telemetry", "camera", "alarm")}
    counts = dict.fromkeys(files, 0)

    def on_connect(client, _ud, _flags, rc, _props=None):
        if rc != 0:
            print(f"MQTT connect rc={rc}", file=sys.stderr)
            return
        client.subscribe(f"{prefix}/+/#")
        print(f"запись → {d} (Ctrl+C — стоп)", file=sys.stderr)

    def on_message(_c, _ud, msg):
        kind = msg.topic.rsplit("/", 1)[-1]
        if kind not in files:
            return
        try:
            obj = json.loads(msg.payload)
        except json.JSONDecodeError:
            print(f"битый JSON в {msg.topic}", file=sys.stderr)
            return
        obj.setdefault("recv_ts", time.time())
        obj["topic"] = msg.topic
        files[kind].write(json.dumps(obj, ensure_ascii=False) + "\n")
        counts[kind] += 1

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message
    client.reconnect_delay_set(1, 10)
    client.connect_async(host, port)
    client.loop_start()

    stop = False

    def _sig(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    try:
        while not stop:
            time.sleep(5)
            print(f"\r{counts}", end="", file=sys.stderr)
    finally:
        client.loop_stop()
        client.disconnect()
        for f in files.values():
            f.close()
        print(file=sys.stderr)


def label(action: str, cls: str | None = None, conc: str | None = None, note: str = "") -> dict:
    d = _session_dir()
    path = d / "labels.jsonl"
    open_path = d / ".open_label"
    now = time.time()
    if action == "start":
        if not cls:
            raise ValueError("нужен --cls")
        if open_path.exists():
            raise RuntimeError(f"метка уже открыта: {open_path.read_text()} — сначала `label stop`")
        rec = {"session": d.name, "t0": now, "cls": cls, "conc": conc, "note": note}
        open_path.write_text(json.dumps(rec, ensure_ascii=False))
        return rec
    if action == "stop":
        if not open_path.exists():
            raise RuntimeError("нет открытой метки")
        rec = json.loads(open_path.read_text())
        rec["t1"] = now
        with path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        open_path.unlink()
        return rec
    raise ValueError(f"action: start|stop, не {action!r}")
