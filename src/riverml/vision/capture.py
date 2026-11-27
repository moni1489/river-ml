"""Захват видеопотока, перебор камер, калибровка ROI и работа с конфигом vision.yaml."""
from __future__ import annotations

import math
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import yaml

if TYPE_CHECKING:
    import numpy as np

RoiBox = tuple[int, int, int, int]
ROI_NAMES: tuple[str, ...] = ("water", "gray", "checker")
OPTIONAL_ROI_NAMES: tuple[str, ...] = ("surface",)
ALL_ROI_NAMES: tuple[str, ...] = (*ROI_NAMES, *OPTIONAL_ROI_NAMES)
DEFAULT_RESOLUTION: tuple[int, int] = (1280, 720)
DEFAULT_ROIS: dict[str, RoiBox] = {
    "water": (160, 80, 320, 200),
    "gray": (20, 20, 80, 80),
    "checker": (160, 300, 320, 140),
}


def union_roi(a: RoiBox, b: RoiBox) -> RoiBox:
    """Возвращает минимальный охватывающий прямоугольник (bounding box) для двух ROI."""
    x1 = min(int(a[0]), int(b[0]))
    y1 = min(int(a[1]), int(b[1]))
    x2 = max(int(a[0]) + int(a[2]), int(b[0]) + int(b[2]))
    y2 = max(int(a[1]) + int(a[3]), int(b[1]) + int(b[3]))
    return (x1, y1, x2 - x1, y2 - y1)


@dataclass(frozen=True)
class CameraInfo:
    """Описание доступной камеры."""

    index: int
    width: int
    height: int
    fps: float | None = None
    backend: str = ""


@dataclass
class VisionConfig:
    """Конфигурация модуля vision (configs/vision.yaml)."""

    cam: int = 0
    node: str = "post-1"
    mode: str = "video"
    interval_s: float = 2.0
    photo_interval_s: float = 600.0
    burst_on_suspect: int = 3
    burst_gap_s: float = 2.0
    baseline_photos: int = 6
    photo_baseline_path: str = "data/cache/photo_baseline.json"
    frame_save_interval_s: float = 30.0
    frames_dir: str = "data/frames"
    baseline_frames: int = 15
    smooth_frames: int = 3
    resolution: tuple[int, int] = DEFAULT_RESOLUTION
    fps: float | None = 30.0
    rois: dict[str, RoiBox] = field(default_factory=lambda: dict(DEFAULT_ROIS))


def _capture_backend() -> int:
    """На Windows используем DirectShow, на остальных ОС — backend по умолчанию."""
    if sys.platform == "win32" and hasattr(cv2, "CAP_DSHOW"):
        return int(cv2.CAP_DSHOW)
    return int(cv2.CAP_ANY)


@contextmanager
def _quiet_opencv_logs():
    """Подавляет шумные предупреждения OpenCV при переборе несуществующих индексов камер."""
    logging_mod = getattr(getattr(cv2, "utils", None), "logging", None)
    if logging_mod is None:
        yield
        return
    prev_level = None
    try:
        prev_level = logging_mod.getLogLevel()
        silent = getattr(logging_mod, "LOG_LEVEL_SILENT", 0)
        logging_mod.setLogLevel(silent)
        yield
    except Exception:
        yield
    finally:
        if prev_level is not None:
            try:
                logging_mod.setLogLevel(prev_level)
            except Exception:
                pass


def _parse_roi(raw: object, name: str) -> RoiBox:
    if isinstance(raw, dict):
        vals = (raw["x"], raw["y"], raw["w"], raw["h"])
    elif isinstance(raw, (list, tuple)) and len(raw) == 4:
        vals = tuple(raw)
    else:
        raise ValueError(f"ROI '{name}' должен быть [x, y, w, h], получено: {raw!r}")
    x, y, w, h = (int(v) for v in vals)
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError(f"Некорректный ROI '{name}': {(x, y, w, h)} (ожидается x,y>=0 и w,h>0)")
    return (x, y, w, h)


def _parse_resolution(raw: object) -> tuple[int, int]:
    """Проверяет и преобразует разрешение в пару (width, height)."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"resolution должен быть [width, height], получено: {raw!r}")
    w, h = int(raw[0]), int(raw[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Некорректное разрешение: {(w, h)} (ожидается width>0 и height>0)")
    return (w, h)


def _set_camera_resolution(cap: cv2.VideoCapture, resolution: tuple[int, int]) -> tuple[int, int]:
    """Выставляет разрешение камеры и сразу возвращает фактические (width, height)."""
    req_w, req_h = _parse_resolution(resolution)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(req_w))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(req_h))
    actual_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    actual_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    return actual_w, actual_h


def load_vision_config(path: Path | str) -> VisionConfig:
    """Загружает VisionConfig из YAML-файла."""
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Некорректный формат YAML в {p}")

    raw_rois = data.get("rois") or {}
    rois: dict[str, RoiBox] = {}
    for name in ROI_NAMES:
        if name in raw_rois:
            rois[name] = _parse_roi(raw_rois[name], name)
        else:
            rois[name] = DEFAULT_ROIS[name]
    for name in OPTIONAL_ROI_NAMES:
        if raw_rois.get(name) is not None:
            rois[name] = _parse_roi(raw_rois[name], name)

    if data.get("resolution") is not None:
        resolution = _parse_resolution(data["resolution"])
    elif data.get("width") is not None or data.get("height") is not None:
        w = int(data["width"]) if data.get("width") is not None else DEFAULT_RESOLUTION[0]
        h = int(data["height"]) if data.get("height") is not None else DEFAULT_RESOLUTION[1]
        resolution = _parse_resolution((w, h))
    else:
        resolution = DEFAULT_RESOLUTION

    smooth_frames = int(data.get("smooth_frames", 3))
    if smooth_frames < 1:
        raise ValueError(f"smooth_frames должен быть >= 1, получено: {smooth_frames}")

    mode = str(data.get("mode", "video")).strip().lower()
    if mode not in ("video", "photo"):
        raise ValueError(f"mode должен быть 'video' или 'photo', получено: {mode!r}")

    photo_interval_s = float(data.get("photo_interval_s", 600.0))
    burst_on_suspect = int(data.get("burst_on_suspect", 3))
    burst_gap_s = float(data.get("burst_gap_s", 2.0))
    baseline_photos = int(data.get("baseline_photos", 6))
    if photo_interval_s <= 0 or burst_on_suspect < 1 or burst_gap_s < 0 or baseline_photos < 1:
        raise ValueError("Некорректные параметры photo-режима в vision.yaml")

    return VisionConfig(
        cam=int(data.get("cam", 0)),
        node=str(data.get("node", "post-1")),
        mode=mode,
        interval_s=float(data.get("interval_s", 2.0)),
        photo_interval_s=photo_interval_s,
        burst_on_suspect=burst_on_suspect,
        burst_gap_s=burst_gap_s,
        baseline_photos=baseline_photos,
        photo_baseline_path=str(data.get("photo_baseline_path", "data/cache/photo_baseline.json")),
        frame_save_interval_s=float(data.get("frame_save_interval_s", 30.0)),
        frames_dir=str(data.get("frames_dir", "data/frames")),
        baseline_frames=int(data.get("baseline_frames", 15)),
        smooth_frames=smooth_frames,
        resolution=resolution,
        fps=float(data["fps"]) if data.get("fps") is not None else None,
        rois=rois,
    )


def save_vision_config(cfg: VisionConfig, path: Path | str) -> Path:
    """Сохраняет VisionConfig в YAML-файл."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    res_w, res_h = _parse_resolution(cfg.resolution)
    payload = {
        "cam": int(cfg.cam),
        "node": cfg.node,
        "mode": cfg.mode,
        "interval_s": float(cfg.interval_s),
        "photo_interval_s": float(cfg.photo_interval_s),
        "burst_on_suspect": int(cfg.burst_on_suspect),
        "burst_gap_s": float(cfg.burst_gap_s),
        "baseline_photos": int(cfg.baseline_photos),
        "photo_baseline_path": cfg.photo_baseline_path,
        "frame_save_interval_s": float(cfg.frame_save_interval_s),
        "frames_dir": cfg.frames_dir,
        "baseline_frames": int(cfg.baseline_frames),
        "smooth_frames": int(cfg.smooth_frames),
        "resolution": [res_w, res_h],
        "fps": float(cfg.fps) if cfg.fps is not None else None,
        "rois": {name: [int(v) for v in cfg.rois[name]] for name in ALL_ROI_NAMES if name in cfg.rois},
    }
    p.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def list_cameras(
    max_index: int = 10,
    resolution: tuple[int, int] | None = DEFAULT_RESOLUTION,
) -> list[CameraInfo]:
    """Перебирает индексы камер 0..max_index-1, выставляет разрешение и возвращает список доступных."""
    api = _capture_backend()
    req_res = _parse_resolution(resolution) if resolution is not None else None
    found: list[CameraInfo] = []
    with _quiet_opencv_logs():
        for idx in range(max_index):
            cap = None
            try:
                cap = cv2.VideoCapture(idx, api)
                if not cap.isOpened():
                    continue
                if req_res is not None:
                    width, height = _set_camera_resolution(cap, req_res)
                else:
                    width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
                    height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                ok, frame = cap.read()
                if (not ok or frame is None) and (width <= 0 or height <= 0):
                    continue
                if frame is not None:
                    if width <= 0:
                        width = int(frame.shape[1])
                    if height <= 0:
                        height = int(frame.shape[0])
                raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
                fps = round(raw_fps, 2) if math.isfinite(raw_fps) and raw_fps > 0 else None
                backend = ""
                if hasattr(cap, "getBackendName"):
                    try:
                        backend = str(cap.getBackendName())
                    except Exception:
                        backend = ""
                found.append(CameraInfo(index=idx, width=width, height=height, fps=fps, backend=backend))
            except Exception:
                continue
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
    return found


def open_camera(
    cam: int,
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
    fps: float | None = None,
) -> cv2.VideoCapture:
    """Открывает камеру по индексу (на Windows через CAP_DSHOW), задаёт и проверяет разрешение."""
    req_w, req_h = _parse_resolution(resolution)
    cap = cv2.VideoCapture(cam, _capture_backend())
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Не удалось открыть камеру с индексом {cam}")
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    actual_w, actual_h = _set_camera_resolution(cap, (req_w, req_h))
    if fps is not None:
        cap.set(cv2.CAP_PROP_FPS, float(fps))
    print(f"Камера {cam}: фактическое разрешение {actual_w}x{actual_h}", file=sys.stderr)
    if (actual_w, actual_h) != (req_w, req_h):
        print(
            f"Предупреждение: камера {cam} не поддержала запрошенное разрешение "
            f"{req_w}x{req_h}, используется {actual_w}x{actual_h}",
            file=sys.stderr,
        )
    return cap


def capture_photo(
    cam: int,
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
    fps: float | None = None,
    warmup_frames: int = 5,
) -> "np.ndarray":
    """Открывает камеру только на один снимок: open -> прогрев N кадров -> 1 кадр -> release."""
    cap = open_camera(cam, resolution=resolution, fps=fps)
    frame = None
    try:
        for _ in range(max(1, int(warmup_frames))):
            ok, candidate = cap.read()
            if ok and candidate is not None:
                frame = candidate
    finally:
        cap.release()
    if frame is None:
        raise RuntimeError(f"Камера {cam} открылась, но не удалось получить снимок")
    return frame


def calibrate(
    cam: int,
    config_path: Path | str = Path("configs/vision.yaml"),
    warmup_frames: int = 5,
    resolution: tuple[int, int] | None = None,
) -> VisionConfig:
    """Захватывает кадр с камеры, даёт выделить 3 ROI мышью (water, gray, checker) и сохраняет конфиг."""
    cfg_path = Path(config_path)
    cfg = load_vision_config(cfg_path) if cfg_path.exists() else VisionConfig()
    cfg.cam = cam
    if resolution is not None:
        cfg.resolution = _parse_resolution(resolution)

    cap = open_camera(cam, resolution=cfg.resolution, fps=cfg.fps)
    frame = None
    try:
        for _ in range(max(1, warmup_frames)):
            ok, candidate = cap.read()
            if ok and candidate is not None:
                frame = candidate
    finally:
        cap.release()

    if frame is None:
        raise RuntimeError(f"Камера {cam} открылась, но не удалось получить кадр")

    rois: dict[str, RoiBox] = {}
    try:
        for name in ROI_NAMES:
            win = f"Select ROI: {name} (ENTER/SPACE=confirm, C=cancel)"
            x, y, w, h = cv2.selectROI(win, frame, fromCenter=False, showCrosshair=True)
            cv2.destroyWindow(win)
            if w <= 0 or h <= 0:
                raise RuntimeError(f"Калибровка отменена на области '{name}'")
            rois[name] = (int(x), int(y), int(w), int(h))
        rois["surface"] = union_roi(rois["water"], rois["checker"])
    finally:
        cv2.destroyAllWindows()

    cfg.rois = rois
    save_vision_config(cfg, cfg_path)
    return cfg
