"""Скользящее окно, вычисление базовой линии и признаков для онлайн-конвейера."""
from riverml.features.window import CHANNELS, FeatureWindow, WindowFeatures, compute_ec25, linear_slope

__all__ = [
    "CHANNELS",
    "FeatureWindow",
    "WindowFeatures",
    "compute_ec25",
    "linear_slope",
]
