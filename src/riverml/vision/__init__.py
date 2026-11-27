"""Модуль компьютерного зрения для оценки цвета, мутности, пены и текстуры воды."""
from __future__ import annotations

from riverml.vision.capture import (
    DEFAULT_RESOLUTION,
    DEFAULT_ROIS,
    CameraInfo,
    RoiBox,
    VisionConfig,
    calibrate,
    capture_photo,
    list_cameras,
    load_vision_config,
    open_camera,
    save_vision_config,
    union_roi,
)
from riverml.vision.features import (
    FeatureExtractor,
    MqttPublisher,
    bgr_to_cielab,
    compute_features,
    compute_frame_hash,
    crop_roi,
    delta_e76,
    michelson_contrast,
    normalize_by_gray_card,
    write_features_jsonl,
)
from riverml.vision.preview import PreviewServer, draw_rois_overlay, encode_jpeg

__all__ = [
    "CameraInfo",
    "DEFAULT_RESOLUTION",
    "DEFAULT_ROIS",
    "FeatureExtractor",
    "MqttPublisher",
    "PreviewServer",
    "RoiBox",
    "VisionConfig",
    "bgr_to_cielab",
    "calibrate",
    "capture_photo",
    "compute_features",
    "compute_frame_hash",
    "crop_roi",
    "delta_e76",
    "draw_rois_overlay",
    "encode_jpeg",
    "list_cameras",
    "load_vision_config",
    "michelson_contrast",
    "normalize_by_gray_card",
    "open_camera",
    "save_vision_config",
    "union_roi",
    "write_features_jsonl",
]
