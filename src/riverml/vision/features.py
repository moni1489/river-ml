"""Извлечение признаков воды (Lab, ΔE76, мутность, пена, текстура) и вывод в MQTT / JSONL."""
from __future__ import annotations

import json
import math
import time
import zlib
from collections import deque
from pathlib import Path
from typing import Literal, Mapping

import cv2
import numpy as np

from riverml.schemas import CameraFeatures
from riverml.vision.capture import ROI_NAMES, RoiBox


def crop_roi(frame: np.ndarray, roi: RoiBox, name: str = "roi") -> np.ndarray:
    """Вырезает область [x, y, w, h] из кадра с проверкой границ."""
    if frame.ndim < 2:
        raise ValueError(f"Ожидается изображение 2D/3D, получено shape={frame.shape}")
    h_img, w_img = frame.shape[:2]
    x, y, w, h = (int(v) for v in roi)
    if w <= 0 or h <= 0:
        raise ValueError(f"ROI '{name}' должен иметь положительные размеры, получено {(x, y, w, h)}")
    if x < 0 or y < 0 or x + w > w_img or y + h > h_img:
        raise ValueError(
            f"ROI '{name}'={(x, y, w, h)} выходит за пределы кадра {(w_img, h_img)}"
        )
    return frame[y : y + h, x : x + w]


def normalize_by_gray_card(
    frame: np.ndarray,
    gray_roi: RoiBox,
    target: float = 128.0,
) -> np.ndarray:
    """Нормирует цвет кадра по серой карточке: gain по каналам BGR к серому target (128)."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Ожидается 3-канальное BGR-изображение, получено shape={frame.shape}")
    patch = crop_roi(frame, gray_roi, "gray")
    mean_bgr = patch.reshape(-1, 3).astype(np.float64).mean(axis=0)
    gain = float(target) / np.maximum(mean_bgr, 1e-6)
    scaled = frame.astype(np.float64) * gain.reshape(1, 1, 3)
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def bgr_to_cielab(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Переводит BGR uint8 в реальные единицы CIELAB: L∈[0,100], a,b∈[-128,127]."""
    lab_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    L = lab_u8[..., 0].astype(np.float64) * (100.0 / 255.0)
    a = lab_u8[..., 1].astype(np.float64) - 128.0
    b = lab_u8[..., 2].astype(np.float64) - 128.0
    return L, a, b


def michelson_contrast(checker_bgr: np.ndarray) -> float:
    """Контраст Майкельсона (p95 - p5) / (p95 + p5) в ROI шахматки."""
    gray = (
        checker_bgr.astype(np.float64)
        if checker_bgr.ndim == 2
        else cv2.cvtColor(checker_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    )
    p5, p95 = np.percentile(gray, [5.0, 95.0])
    denom = float(p95 + p5)
    if denom <= 1e-6:
        return 0.0
    return float((p95 - p5) / denom)


def compute_frame_hash(frame: np.ndarray, size: tuple[int, int] = (32, 18)) -> str:
    """CRC32-хеш уменьшенного серого кадра для выявления залипших/повторяющихся кадров."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    thumb = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return f"{zlib.crc32(np.ascontiguousarray(thumb).tobytes()):08x}"


def delta_e76(
    lab: tuple[float, float, float],
    baseline_lab: tuple[float, float, float],
) -> float:
    """Евклидово расстояние ΔE76 между двумя цветами в CIELAB."""
    return float(
        math.sqrt(
            (lab[0] - baseline_lab[0]) ** 2
            + (lab[1] - baseline_lab[1]) ** 2
            + (lab[2] - baseline_lab[2]) ** 2
        )
    )


class FeatureExtractor:
    """Вычисление признаков CameraFeatures по кадру с накоплением базовой медианы и сглаживанием."""

    def __init__(
        self,
        rois: Mapping[str, RoiBox],
        node: str = "post-1",
        baseline_frames: int = 15,
        baseline_lab: tuple[float, float, float] | None = None,
        baseline_contrast: float | None = None,
        smooth_frames: int = 3,
        baseline_rolling: bool = False,
        baseline_cache_path: Path | str | None = None,
    ) -> None:
        missing = [name for name in ROI_NAMES if name not in rois]
        if missing:
            raise ValueError(f"Отсутствуют обязательные ROI: {missing}")
        if baseline_frames < 1:
            raise ValueError("baseline_frames должен быть >= 1")
        if smooth_frames < 1:
            raise ValueError("smooth_frames должен быть >= 1")
        self.rois: dict[str, RoiBox] = {k: tuple(int(v) for v in rois[k]) for k in ROI_NAMES}  # type: ignore[assignment]
        if rois.get("surface") is not None:
            self.rois["surface"] = tuple(int(v) for v in rois["surface"])  # type: ignore[assignment]
        self.node = node
        self.baseline_frames = int(baseline_frames)
        self.smooth_frames = int(smooth_frames)
        self.baseline_rolling = bool(baseline_rolling)
        self.baseline_cache_path = Path(baseline_cache_path) if baseline_cache_path is not None else None
        self.baseline_lab: tuple[float, float, float] | None = (
            tuple(float(v) for v in baseline_lab) if baseline_lab is not None else None  # type: ignore[assignment]
        )
        self.baseline_contrast: float | None = (
            float(baseline_contrast) if baseline_contrast is not None else None
        )
        self._lab_hist: deque[tuple[float, float, float]] = deque(maxlen=self.baseline_frames)
        self._contrast_hist: deque[float] = deque(maxlen=self.baseline_frames)
        self._de_hist: deque[float] = deque(maxlen=self.smooth_frames)
        self._turb_hist: deque[float] = deque(maxlen=self.smooth_frames)
        self._foam_hist: deque[float] = deque(maxlen=self.smooth_frames)

        if self.baseline_rolling and self.baseline_cache_path is not None and self.baseline_cache_path.exists():
            self._load_baseline_cache()

    def _load_baseline_cache(self) -> None:
        if self.baseline_cache_path is None or not self.baseline_cache_path.exists():
            return
        try:
            payload = json.loads(self.baseline_cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return
        for item in payload.get("lab_hist") or []:
            if isinstance(item, (list, tuple)) and len(item) == 3:
                self._lab_hist.append((float(item[0]), float(item[1]), float(item[2])))
        for c in payload.get("contrast_hist") or []:
            self._contrast_hist.append(float(c))

    def _save_baseline_cache(self) -> None:
        if self.baseline_cache_path is None or not self._lab_hist or not self._contrast_hist:
            return
        arr = np.asarray(self._lab_hist, dtype=np.float64)
        med = np.median(arr, axis=0)
        base_c = float(np.median(np.asarray(self._contrast_hist, dtype=np.float64)))
        payload = {
            "node": self.node,
            "baseline_photos": self.baseline_frames,
            "baseline_lab": [float(med[0]), float(med[1]), float(med[2])],
            "baseline_contrast": base_c,
            "lab_hist": [[float(x) for x in row] for row in self._lab_hist],
            "contrast_hist": [float(x) for x in self._contrast_hist],
        }
        self.baseline_cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _resolve_baseline(
        self,
        lab: tuple[float, float, float],
        contrast: float,
        *,
        update_baseline: bool = True,
    ) -> tuple[tuple[float, float, float], float]:
        if self.baseline_rolling:
            if self._lab_hist:
                arr = np.asarray(self._lab_hist, dtype=np.float64)
                med = np.median(arr, axis=0)
                base_lab = (float(med[0]), float(med[1]), float(med[2]))
            else:
                base_lab = lab

            if self._contrast_hist:
                base_c = float(np.median(np.asarray(self._contrast_hist, dtype=np.float64)))
            else:
                base_c = contrast

            if update_baseline:
                self._lab_hist.append(lab)
                self._contrast_hist.append(contrast)
                self._save_baseline_cache()
            return base_lab, base_c

        if self.baseline_lab is None:
            self._lab_hist.append(lab)
            arr = np.asarray(self._lab_hist, dtype=np.float64)
            med = np.median(arr, axis=0)
            base_lab = (float(med[0]), float(med[1]), float(med[2]))
            if len(self._lab_hist) >= self.baseline_frames:
                self.baseline_lab = base_lab
        else:
            base_lab = self.baseline_lab

        if self.baseline_contrast is None:
            self._contrast_hist.append(contrast)
            base_c = float(np.median(np.asarray(self._contrast_hist, dtype=np.float64)))
            if len(self._contrast_hist) >= self.baseline_frames:
                self.baseline_contrast = base_c
        else:
            base_c = self.baseline_contrast

        return base_lab, base_c

    def extract(
        self,
        frame: np.ndarray,
        recv_ts: float | None = None,
        frame_path: str | None = None,
        capture: Literal["video", "photo_scheduled", "photo_burst"] | None = None,
    ) -> CameraFeatures:
        """Извлекает и валидирует признаки CameraFeatures из BGR-кадра."""
        ts = float(time.time() if recv_ts is None else recv_ts)
        norm = normalize_by_gray_card(frame, self.rois["gray"], target=128.0)
        water = crop_roi(norm, self.rois["water"], "water")
        checker = crop_roi(frame, self.rois["checker"], "checker")

        L_arr, a_arr, b_arr = bgr_to_cielab(water)
        L_mean = float(np.mean(L_arr))
        a_mean = float(np.mean(a_arr))
        b_mean = float(np.mean(b_arr))

        contrast = michelson_contrast(checker)
        # В rolling photo-режиме базу обновляют только плановые снимки (photo_scheduled)
        update_base = (capture != "photo_burst") if self.baseline_rolling else True
        base_lab, base_c = self._resolve_baseline(
            (L_mean, a_mean, b_mean),
            contrast,
            update_baseline=update_base,
        )

        de_raw = delta_e76((L_mean, a_mean, b_mean), base_lab)
        if base_c > 1e-6:
            turbidity_raw = float(1.0 - contrast / base_c)
        else:
            turbidity_raw = 0.0
        turbidity_clipped = float(np.clip(turbidity_raw, 0.0, 1.0))

        if "surface" in self.rois:
            surface = crop_roi(norm, self.rois["surface"], "surface")
            L_surf, a_surf, b_surf = bgr_to_cielab(surface)
            chroma_surf = np.hypot(a_surf, b_surf)
            foam_frac_raw = float(np.mean((L_surf > 90.0) & (chroma_surf < 10.0)))
        else:
            top_h = max(1, int(round(water.shape[0] * 0.2)))
            L_top = L_arr[:top_h, :]
            chroma_top = np.hypot(a_arr[:top_h, :], b_arr[:top_h, :])
            foam_frac_raw = float(np.mean((L_top > 90.0) & (chroma_top < 10.0)))

        self._de_hist.append(de_raw)
        self._turb_hist.append(turbidity_clipped)
        self._foam_hist.append(foam_frac_raw)

        de = float(np.median(np.asarray(self._de_hist, dtype=np.float64)))
        turbidity = float(np.median(np.asarray(self._turb_hist, dtype=np.float64)))
        foam_frac = float(np.median(np.asarray(self._foam_hist, dtype=np.float64)))

        water_gray = cv2.cvtColor(water, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(water_gray, cv2.CV_64F)
        texture = float(np.std(lap))
        frame_hash = compute_frame_hash(frame)

        return CameraFeatures(
            node=self.node,
            recv_ts=ts,
            L=L_mean,
            a=a_mean,
            b=b_mean,
            dE=de,
            turbidity=turbidity,
            foam_frac=foam_frac,
            texture=texture,
            dE_raw=de_raw,
            turbidity_raw=turbidity_raw,
            foam_frac_raw=foam_frac_raw,
            contrast=contrast,
            contrast_base=base_c,
            frame_hash=frame_hash,
            capture=capture,
            frame=frame_path,
        )


def compute_features(
    frame: np.ndarray,
    rois: Mapping[str, RoiBox],
    baseline_lab: tuple[float, float, float] | None = None,
    baseline_contrast: float | None = None,
    node: str = "post-1",
    recv_ts: float | None = None,
    frame_path: str | None = None,
    smooth_frames: int = 1,
) -> CameraFeatures:
    """Разовый расчёт CameraFeatures для одного кадра и заданной базы."""
    ext = FeatureExtractor(
        rois=rois,
        node=node,
        baseline_frames=1,
        baseline_lab=baseline_lab,
        baseline_contrast=baseline_contrast,
        smooth_frames=smooth_frames,
    )
    return ext.extract(frame, recv_ts=recv_ts, frame_path=frame_path)


def write_features_jsonl(path: Path | str, feat: CameraFeatures) -> None:
    """Дописывает одну запись CameraFeatures в JSONL-файл."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(feat.model_dump_json() + "\n")


class MqttPublisher:
    """Публикация CameraFeatures в MQTT water/<node>/camera (paho-mqtt v2)."""

    def __init__(self, host: str, port: int = 1883, prefix: str = "water") -> None:
        import paho.mqtt.client as mqtt

        self.host = host
        self.port = int(port)
        self.prefix = prefix
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.reconnect_delay_set(1, 10)
        self.client.connect_async(self.host, self.port)
        self.client.loop_start()

    def publish(self, feat: CameraFeatures) -> None:
        topic = f"{self.prefix}/{feat.node}/camera"
        self.client.publish(topic, feat.model_dump_json())

    def close(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()

    def __enter__(self) -> MqttPublisher:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
