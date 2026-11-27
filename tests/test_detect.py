import math

import numpy as np
import pandas as pd

from riverml.cli import _load_for_cli
from riverml.detect.evaluate import noise_eps, score_events
from riverml.detect.mad import MAD_TO_SIGMA, MadParams


def test_score_events_matches_us_and_ns_index():
    n = 120
    label = np.zeros(n, dtype=bool)
    label[20:30] = True
    label[70:80] = True
    alarm = np.zeros(n, dtype=bool)
    alarm[22:28] = True
    alarm[100:103] = True

    idx_us = pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC").as_unit("us")
    idx_ns = idx_us.as_unit("ns")

    m_us = score_events(alarm, label, idx_us, tol=5)
    m_ns = score_events(alarm, label, idx_ns, tol=5)

    assert m_us == m_ns
    assert (m_us.n_events, m_us.detected, m_us.false_alarms) == (2, 1, 1)
    assert math.isfinite(m_us.false_alarms_per_hour)
    # 120 samples - 2 covered windows ([15..34] = 20, [65..84] = 20) = 80 normal minutes = 4/3 hours
    assert abs(m_us.false_alarms_per_hour - 1.0 / (80 / 60.0)) < 1e-9


def test_score_events_handles_degenerate_index():
    label = np.zeros(5, dtype=bool)
    alarm = np.zeros(5, dtype=bool)
    alarm[2] = True
    idx_dup = pd.DatetimeIndex(["2026-01-01T00:00:00Z"] * 5)
    m_dup = score_events(alarm, label, idx_dup, tol=1)
    assert math.isnan(m_dup.false_alarms_per_hour)

    m_single = score_events(alarm[:1], label[:1], idx_dup[:1], tol=1)
    assert math.isnan(m_single.false_alarms_per_hour)


def test_noise_eps_uses_rolling_mad():
    # Step-like plateaus every 5 samples + gentle linear drift:
    # consecutive diffs are mostly 0 (median diff = 0), while rolling MAD is > 0.
    n = 300
    x = np.repeat(np.arange(n // 5, dtype=float) * 0.05, 5)
    df = pd.DataFrame({"ph": x, "label": np.zeros(n, dtype=bool)})

    eps = noise_eps(df, ("ph",), window=30)
    # Within each 30-sample window values span 6 steps of 0.05 => MAD ≈ 0.05..0.075
    w = np.lib.stride_tricks.sliding_window_view(x, 30)
    expected_mad = float(np.median(np.median(np.abs(w - np.median(w, axis=1, keepdims=True)), axis=1)))
    assert abs(eps["ph"] - max(MAD_TO_SIGMA * expected_mad, 0.05)) < 1e-12
    assert eps["ph"] > 0.05  # strictly above the 0.05 quant


def test_default_max_freeze_is_60():
    assert MadParams().max_freeze == 60


def test_cli_all_channels_loader(tmp_path):
    d = tmp_path / "gecco2018"
    d.mkdir()
    n = 40
    t = pd.date_range("2018-01-01", periods=n, freq="1min")
    pd.DataFrame(
        {
            "Unnamed: 0": np.arange(n),
            "Time": t,
            "Tp": 10.0,
            "Cl": 0.2,
            "pH": 7.5,
            "Redox": 700.0,
            "Leit": 0.04,
            "Trueb": 0.01,
            "Cl_2": 0.15,
            "Fm": 1.2,
            "Fm_2": 1.3,
            "EVENT": False,
        }
    ).to_csv(d / "1_gecco2018_water_quality.csv", index=False)

    df, chs = _load_for_cli("gecco2018", tmp_path, all_channels=True)
    assert "Unnamed: 0" not in df.columns
    assert "Time" not in df.columns
    assert "EVENT" not in df.columns
    assert set(chs) == {"t_water", "Cl", "ph", "Redox", "ec", "turb", "Cl_2", "Fm", "Fm_2"}
