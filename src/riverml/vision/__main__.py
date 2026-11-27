"""CLI для модуля компьютерного зрения: `python -m riverml.vision {list,calibrate,run}`."""
from __future__ import annotations

import argparse
import json
import math
import re
import signal
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from riverml.schemas import CameraFeatures, EdgeState, Telemetry
from riverml.vision.capture import (
    DEFAULT_RESOLUTION,
    VisionConfig,
    calibrate,
    capture_photo,
    list_cameras,
    load_vision_config,
    open_camera,
)
from riverml.vision.features import FeatureExtractor, MqttPublisher
from riverml.vision.preview import PreviewServer

_TS_NAME_RE = re.compile(r"(\d{8})[-_](\d{6})")
_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_photo_timestamp(path: Path) -> float:
    """Извлекает unix timestamp из имени вида YYYYMMDD-HHMMSS (или mtime файла)."""
    m = _TS_NAME_RE.search(path.stem)
    if m:
        try:
            dt = datetime.strptime(f"{m.group(1)}-{m.group(2)}", "%Y%m%d-%H%M%S")
            return dt.timestamp()
        except ValueError:
            pass
    return float(path.stat().st_mtime)


class PhotoController:
    """Энергоэффективный контроллер photo-режима: плановые снимки + серия по suspect/alarm."""

    def __init__(
        self,
        extractor: FeatureExtractor,
        *,
        photo_interval_s: float = 600.0,
        burst_on_suspect: int = 3,
        burst_gap_s: float = 2.0,
        burst_cooldown_s: float = 60.0,
        frames_dir: Path | str = Path("data/frames"),
        node: str = "post-1",
        capture_fn: Callable[[], np.ndarray] | None = None,
        emit_fn: Callable[[CameraFeatures], None] | None = None,
        on_frame: Callable[[np.ndarray], None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        save_frames: bool = True,
    ) -> None:
        self.extractor = extractor
        self.photo_interval_s = float(photo_interval_s)
        self.burst_on_suspect = int(burst_on_suspect)
        self.burst_gap_s = float(burst_gap_s)
        self.burst_cooldown_s = float(burst_cooldown_s)
        self.frames_dir = Path(frames_dir)
        self.node = node
        self.capture_fn = capture_fn
        self.emit_fn = emit_fn
        self.on_frame = on_frame
        self.sleep_fn = sleep_fn
        self.save_frames = bool(save_frames)

        self.last_scheduled_ts: float = -math.inf
        self.last_burst_ts: float = -math.inf
        self._pending_burst: bool = False
        self._lock = threading.Lock()

    def on_telemetry(self, msg: Telemetry, now: float | None = None) -> bool:
        """Регистрирует запрос на серию снимков при `edge_state` suspect/alarm и соблюдении cooldown > 60 с."""
        if msg.edge_state not in (EdgeState.SUSPECT, EdgeState.ALARM):
            return False
        t = float(time.time() if now is None else now)
        with self._lock:
            if (t - self.last_burst_ts) <= self.burst_cooldown_s or self._pending_burst:
                return False
            self._pending_burst = True
            return True

    def _take_and_emit(
        self,
        ts: float,
        capture_kind: Literal["photo_scheduled", "photo_burst"],
    ) -> CameraFeatures:
        if self.capture_fn is None:
            raise RuntimeError("capture_fn не задана")
        frame = self.capture_fn()
        if self.on_frame is not None:
            self.on_frame(frame)
        frame_path_str: str | None = None
        if self.save_frames:
            self.frames_dir.mkdir(parents=True, exist_ok=True)
            saved_path = self.frames_dir / f"{self.node}_{capture_kind}_{int(ts * 1000)}.jpg"
            if cv2.imwrite(str(saved_path), frame):
                frame_path_str = saved_path.as_posix()
        feat = self.extractor.extract(frame, recv_ts=ts, frame_path=frame_path_str, capture=capture_kind)
        if self.emit_fn is not None:
            self.emit_fn(feat)
        return feat

    def step(self, now: float | None = None) -> list[CameraFeatures]:
        """Выполняет плановый снимок и/или отложенную серию снимков на момент `now`."""
        t = float(time.time() if now is None else now)
        emitted: list[CameraFeatures] = []

        with self._lock:
            do_burst = self._pending_burst
            if do_burst:
                self._pending_burst = False
                self.last_burst_ts = t

        if do_burst:
            for k in range(self.burst_on_suspect):
                shot_ts = t + k * self.burst_gap_s if self.sleep_fn is not time.sleep else time.time()
                emitted.append(self._take_and_emit(shot_ts, "photo_burst"))
                if k < self.burst_on_suspect - 1 and self.burst_gap_s > 0:
                    self.sleep_fn(self.burst_gap_s)

        if (t - self.last_scheduled_ts) >= self.photo_interval_s:
            sched_ts = t if self.sleep_fn is not time.sleep else time.time()
            emitted.append(self._take_and_emit(sched_ts, "photo_scheduled"))
            self.last_scheduled_ts = t

        return emitted


def process_input_dir(
    input_dir: Path,
    extractor: FeatureExtractor,
    *,
    emit_fn: Callable[[CameraFeatures], None],
    on_frame: Callable[[np.ndarray], None] | None = None,
) -> list[CameraFeatures]:
    """Обрабатывает все jpg/png из папки (сортировка по YYYYMMDD-HHMMSS или mtime)."""
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Каталог изображений не найден: {input_dir}")

    files = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS]
    stamped = sorted(((parse_photo_timestamp(p), p.name, p) for p in files), key=lambda x: (x[0], x[1]))

    results: list[CameraFeatures] = []
    for ts, _name, path in stamped:
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"Предупреждение: не удалось прочитать изображение {path}", file=sys.stderr)
            continue
        if on_frame is not None:
            on_frame(frame)
        feat = extractor.extract(frame, recv_ts=ts, frame_path=path.as_posix(), capture="photo_scheduled")
        emit_fn(feat)
        results.append(feat)
    return results


def cmd_list(a: argparse.Namespace) -> int:
    cfg_path_raw = getattr(a, "config", None)
    cfg_path = Path(cfg_path_raw) if cfg_path_raw else Path("configs/vision.yaml")
    resolution = load_vision_config(cfg_path).resolution if cfg_path.exists() else DEFAULT_RESOLUTION
    cams = list_cameras(max_index=a.max_index, resolution=resolution)
    if not cams:
        print("Доступные камеры не найдены.", file=sys.stderr)
        return 0
    for c in cams:
        fps_str = f"{c.fps:.2f}" if c.fps is not None else "n/a"
        backend_str = f" [{c.backend}]" if c.backend else ""
        print(f"cam={c.index}: {c.width}x{c.height} @ {fps_str} fps{backend_str}")
    return 0


def cmd_calibrate(a: argparse.Namespace) -> int:
    cfg_path = Path(a.config)
    cam = a.cam
    if cam is None:
        cam = load_vision_config(cfg_path).cam if cfg_path.exists() else 0
    cfg = calibrate(cam=cam, config_path=cfg_path)
    print(f"Сохранено в {cfg_path}: cam={cfg.cam}, rois={cfg.rois}")
    return 0


def _run_video(
    a: argparse.Namespace,
    cfg: VisionConfig,
    cam: int,
    node: str,
    frames_dir: Path,
    emit_fn: Callable[[CameraFeatures], None],
    on_frame: Callable[[np.ndarray], None] | None = None,
) -> int:
    interval_s = cfg.interval_s if a.interval is None else a.interval
    frame_interval_s = cfg.frame_save_interval_s if a.frame_interval is None else a.frame_interval
    extractor = FeatureExtractor(
        rois=cfg.rois,
        node=node,
        baseline_frames=cfg.baseline_frames,
        smooth_frames=cfg.smooth_frames,
    )

    cap = open_camera(cam, resolution=cfg.resolution, fps=cfg.fps)
    stop = False

    def _sig(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    last_frame_save = -1e18
    processed = 0

    try:
        while not stop:
            t0 = time.monotonic()
            ok, frame = cap.read()
            if not ok or frame is None:
                print(f"Предупреждение: не удалось прочитать кадр с камеры {cam}", file=sys.stderr)
                time.sleep(min(interval_s, 0.5))
                continue

            if on_frame is not None:
                on_frame(frame)

            now = time.time()
            frame_path_str: str | None = None
            if now - last_frame_save >= frame_interval_s:
                frames_dir.mkdir(parents=True, exist_ok=True)
                saved_path = frames_dir / f"{node}_{int(now * 1000)}.jpg"
                if cv2.imwrite(str(saved_path), frame):
                    frame_path_str = saved_path.as_posix()
                    last_frame_save = now

            feat = extractor.extract(frame, recv_ts=now, frame_path=frame_path_str, capture="video")
            emit_fn(feat)

            processed += 1
            if a.max_frames is not None and processed >= a.max_frames:
                break

            elapsed = time.monotonic() - t0
            remaining = interval_s - elapsed
            if remaining > 0 and not stop:
                time.sleep(remaining)
    finally:
        cap.release()

    return 0


def _run_photo(
    a: argparse.Namespace,
    cfg: VisionConfig,
    cam: int,
    node: str,
    frames_dir: Path,
    emit_fn: Callable[[CameraFeatures], None],
    on_frame: Callable[[np.ndarray], None] | None = None,
) -> int:
    extractor = FeatureExtractor(
        rois=cfg.rois,
        node=node,
        baseline_frames=cfg.baseline_photos,
        smooth_frames=1,
        baseline_rolling=True,
        baseline_cache_path=cfg.photo_baseline_path,
    )

    if a.input_dir is not None:
        process_input_dir(Path(a.input_dir), extractor, emit_fn=emit_fn, on_frame=on_frame)
        return 0

    photo_interval_s = cfg.photo_interval_s if a.interval is None else a.interval
    controller = PhotoController(
        extractor,
        photo_interval_s=photo_interval_s,
        burst_on_suspect=cfg.burst_on_suspect,
        burst_gap_s=cfg.burst_gap_s,
        burst_cooldown_s=60.0,
        frames_dir=frames_dir,
        node=node,
        capture_fn=lambda: capture_photo(cam, resolution=cfg.resolution, fps=cfg.fps, warmup_frames=5),
        emit_fn=emit_fn,
        on_frame=on_frame,
    )

    tel_client = None
    if a.host:
        import paho.mqtt.client as mqtt

        tel_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

        def on_connect(c, _ud, _flags, rc, _props=None):
            if rc == 0:
                c.subscribe(f"water/{node}/telemetry")

        def on_message(_c, _ud, msg):
            try:
                obj = json.loads(msg.payload)
                if isinstance(obj, dict):
                    obj.pop("topic", None)
                tel = Telemetry.model_validate(obj)
                if tel.node == node:
                    controller.on_telemetry(tel)
            except Exception as exc:
                print(f"Предупреждение: ошибка телеметрии в photo-режиме: {exc}", file=sys.stderr)

        tel_client.on_connect = on_connect
        tel_client.on_message = on_message
        tel_client.reconnect_delay_set(1, 10)
        tel_client.connect_async(a.host, a.port)
        tel_client.loop_start()

    stop = False

    def _sig(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    processed = 0
    try:
        while not stop:
            emitted = controller.step()
            processed += len(emitted)
            if a.max_frames is not None and processed >= a.max_frames:
                break
            time.sleep(0.5)
    finally:
        if tel_client is not None:
            tel_client.loop_stop()
            tel_client.disconnect()

    return 0


def cmd_run(a: argparse.Namespace) -> int:
    cfg_path = Path(a.config)
    cfg = load_vision_config(cfg_path) if cfg_path.exists() else VisionConfig()

    mode = (a.mode or cfg.mode).strip().lower()
    cam = cfg.cam if a.cam is None else a.cam
    node = cfg.node if a.node is None else a.node
    frames_dir = Path(cfg.frames_dir if a.frames_dir is None else a.frames_dir)

    out_file = None
    if a.out:
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_file = out_path.open("a", buffering=1, encoding="utf-8")

    mqtt_pub = MqttPublisher(host=a.host, port=a.port) if a.host else None

    preview: PreviewServer | None = None
    preview_port = int(getattr(a, "preview_port", 8090))
    if preview_port > 0:
        preview = PreviewServer(
            port=preview_port,
            fps=8.0,
            jpeg_quality=70,
            rois=cfg.rois,
            draw_roi=bool(getattr(a, "preview_roi", False)),
        ).start()
        print(
            f"HTTP-предпросмотр: http://localhost:{preview.port}/stream и /snapshot",
            file=sys.stderr,
        )

    def emit_fn(feat: CameraFeatures) -> None:
        line = feat.model_dump_json()
        if out_file is not None:
            out_file.write(line + "\n")
        if mqtt_pub is not None:
            mqtt_pub.publish(feat)
        if out_file is None and mqtt_pub is None:
            print(line, flush=True)

    on_frame = preview.update if preview is not None else None
    try:
        if mode == "photo":
            return _run_photo(a, cfg, cam, node, frames_dir, emit_fn, on_frame=on_frame)
        return _run_video(a, cfg, cam, node, frames_dir, emit_fn, on_frame=on_frame)
    finally:
        if preview is not None:
            preview.stop()
        if out_file is not None:
            out_file.close()
        if mqtt_pub is not None:
            mqtt_pub.close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m riverml.vision")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="Показать доступные камеры")
    p.add_argument("--max-index", type=int, default=10)
    p.add_argument("--config", default="configs/vision.yaml")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("calibrate", help="Выделить ROI (water, gray, checker) на кадре камеры")
    p.add_argument("--cam", type=int, default=None)
    p.add_argument("--config", default="configs/vision.yaml")
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("run", help="Запуск расчёта признаков камеры (video или photo)")
    p.add_argument("--mode", choices=("video", "photo"), default=None, help="Режим съёмки (по умолчанию из конфига)")
    p.add_argument("--input-dir", default=None, help="Папка с jpg/png для пакетной обработки в photo-режиме")
    p.add_argument("--cam", type=int, default=None)
    p.add_argument("--config", default="configs/vision.yaml")
    p.add_argument("--node", default=None)
    p.add_argument("--host", default=None, help="MQTT-брокер (если не задан, в MQTT не публикуется)")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--out", default=None, help="Путь к выходному JSONL")
    p.add_argument("--frames-dir", default=None, help="Каталог сохранения кадров")
    p.add_argument("--interval", type=float, default=None, help="Интервал между кадрами/фото, с")
    p.add_argument("--frame-interval", type=float, default=None, help="Интервал сохранения кадра в video-режиме, с")
    p.add_argument("--max-frames", type=int, default=None, help="Остановиться после N кадров")
    p.add_argument(
        "--preview-port",
        type=int,
        default=8090,
        help="HTTP-порт MJPEG/snapshot предпросмотра (по умолчанию 8090; 0 = выключено)",
    )
    p.add_argument("--preview-roi", action="store_true", help="Рисовать рамки ROI поверх кадра предпросмотра")
    p.set_defaults(fn=cmd_run)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
