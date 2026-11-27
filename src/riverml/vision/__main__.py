"""CLI для модуля компьютерного зрения: `python -m riverml.vision {list,calibrate,run}`."""
from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

import cv2

from riverml.vision.capture import (
    DEFAULT_RESOLUTION,
    VisionConfig,
    calibrate,
    list_cameras,
    load_vision_config,
    open_camera,
)
from riverml.vision.features import FeatureExtractor, MqttPublisher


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


def cmd_run(a: argparse.Namespace) -> int:
    cfg_path = Path(a.config)
    cfg = load_vision_config(cfg_path) if cfg_path.exists() else VisionConfig()

    cam = cfg.cam if a.cam is None else a.cam
    node = cfg.node if a.node is None else a.node
    interval_s = cfg.interval_s if a.interval is None else a.interval
    frame_interval_s = cfg.frame_save_interval_s if a.frame_interval is None else a.frame_interval
    frames_dir = Path(cfg.frames_dir if a.frames_dir is None else a.frames_dir)

    extractor = FeatureExtractor(
        rois=cfg.rois,
        node=node,
        baseline_frames=cfg.baseline_frames,
        smooth_frames=cfg.smooth_frames,
    )

    cap = open_camera(cam, resolution=cfg.resolution, fps=cfg.fps)
    out_file = None
    if a.out:
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_file = out_path.open("a", buffering=1, encoding="utf-8")

    mqtt_pub = MqttPublisher(host=a.host, port=a.port) if a.host else None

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

            now = time.time()
            frame_path_str: str | None = None
            if now - last_frame_save >= frame_interval_s:
                frames_dir.mkdir(parents=True, exist_ok=True)
                saved_path = frames_dir / f"{node}_{int(now * 1000)}.jpg"
                if cv2.imwrite(str(saved_path), frame):
                    frame_path_str = saved_path.as_posix()
                    last_frame_save = now

            feat = extractor.extract(frame, recv_ts=now, frame_path=frame_path_str)
            line = feat.model_dump_json()

            if out_file is not None:
                out_file.write(line + "\n")
            if mqtt_pub is not None:
                mqtt_pub.publish(feat)
            if out_file is None and mqtt_pub is None:
                print(line, flush=True)

            processed += 1
            if a.max_frames is not None and processed >= a.max_frames:
                break

            elapsed = time.monotonic() - t0
            remaining = interval_s - elapsed
            if remaining > 0 and not stop:
                time.sleep(remaining)
    finally:
        cap.release()
        if out_file is not None:
            out_file.close()
        if mqtt_pub is not None:
            mqtt_pub.close()

    return 0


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

    p = sub.add_parser("run", help="Запуск расчёта признаков камеры раз в 2 с")
    p.add_argument("--cam", type=int, default=None)
    p.add_argument("--config", default="configs/vision.yaml")
    p.add_argument("--node", default=None)
    p.add_argument("--host", default=None, help="MQTT-брокер (если не задан, в MQTT не публикуется)")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--out", default=None, help="Путь к выходному JSONL")
    p.add_argument("--frames-dir", default=None, help="Каталог сохранения кадров (раз в 30 с)")
    p.add_argument("--interval", type=float, default=None, help="Интервал обработки кадров, с")
    p.add_argument("--frame-interval", type=float, default=None, help="Интервал сохранения кадра, с")
    p.add_argument("--max-frames", type=int, default=None, help="Остановиться после N кадров")
    p.set_defaults(fn=cmd_run)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
