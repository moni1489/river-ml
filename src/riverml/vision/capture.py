"""Захват видеопотока, перебор камер, калибровка ROI и работа с конфигом vision.yaml."""
from __future__ import annotations

import math
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import yaml

RoiBox = tuple[int, int, int, int]
ROI_NAMES: tuple[str, ...] = ("water", "gray", "checker")
DEFAULT_ROIS: dict[str, RoiBox] = {
    "water": (160, 80, 320, 200),
    "gray": (20, 20, 80, 80),
    "checker": (160, 300, 320, 140),
}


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
    interval_s: float = 2.0
    frame_save_interval_s: float = 30.0
    frames_dir: str = "data/frames"
    baseline_frames: int = 15
    width: int | None = 640
    height: int | None = 480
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

    return VisionConfig(
        cam=int(data.get("cam", 0)),
        node=str(data.get("node", "post-1")),
        interval_s=float(data.get("interval_s", 2.0)),
        frame_save_interval_s=float(data.get("frame_save_interval_s", 30.0)),
        frames_dir=str(data.get("frames_dir", "data/frames")),
        baseline_frames=int(data.get("baseline_frames", 15)),
        width=int(data["width"]) if data.get("width") is not None else None,
        height=int(data["height"]) if data.get("height") is not None else None,
        fps=float(data["fps"]) if data.get("fps") is not None else None,
        rois=rois,
    )


def save_vision_config(cfg: VisionConfig, path: Path | str) -> Path:
    """Сохраняет VisionConfig в YAML-файл."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cam": int(cfg.cam),
        "node": cfg.node,
        "interval_s": float(cfg.interval_s),
        "frame_save_interval_s": float(cfg.frame_save_interval_s),
        "frames_dir": cfg.frames_dir,
        "baseline_frames": int(cfg.baseline_frames),
        "width": int(cfg.width) if cfg.width is not None else None,
        "height": int(cfg.height) if cfg.height is not None else None,
        "fps": float(cfg.fps) if cfg.fps is not None else None,
        "rois": {name: [int(v) for v in cfg.rois[name]] for name in ROI_NAMES},
    }
    p.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def list_cameras(max_index: int = 10) -> list[CameraInfo]:
    """Перебирает индексы камер 0..max_index-1 и возвращает список доступных."""
    api = _capture_backend()
    found: list[CameraInfo] = []
    with _quiet_opencv_logs():
        for idx in range(max_index):
            cap = None
            try:
                cap = cv2.VideoCapture(idx, api)
                if not cap.isOpened():
                    continue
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
    width: int | None = None,
    height: int | None = None,
    fps: float | None = None,
) -> cv2.VideoCapture:
    """Открывает камеру по индексу (на Windows через CAP_DSHOW) и настраивает параметры."""
    cap = cv2.VideoCapture(cam, _capture_backend())
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Не удалось открыть камеру с индексом {cam}")
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    if width is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    if height is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    if fps is not None:
        cap.set(cv2.CAP_PROP_FPS, float(fps))
    return cap


def calibrate(
    cam: int,
    config_path: Path | str = Path("configs/vision.yaml"),
    warmup_frames: int = 5,
) -> VisionConfig:
    """Захватывает кадр с камеры, даёт выделить 3 ROI мышью (water, gray, checker) и сохраняет конфиг."""
    cfg_path = Path(config_path)
    cfg = load_vision_config(cfg_path) if cfg_path.exists() else VisionConfig()
    cfg.cam = cam

    cap = open_camera(cam, width=cfg.width, height=cfg.height, fps=cfg.fps)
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
    finally:
        cv2.destroyAllWindows()

    cfg.rois = rois
    save_vision_config(cfg, cfg_path)
    return cfg
