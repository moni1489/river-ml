import numpy as np
import pandas as pd
import pytest

from riverml.datasets.load import CHANNELS
from riverml.detect.evaluate import noise_eps, score_events
from riverml.models.event_detector import (
    EVENT_FEATURE_NAMES,
    EventDetectorLGBM,
    build_event_features,
)


def _make_synthetic_water(
    n: int = 360,
    seed: int = 7,
    ec_scale: float = 1.0,
    turb_scale: float = 1.0,
    ec_offset: float = 0.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="1min", tz="UTC").as_unit("ns")
    ph = 8.1 + rng.normal(0.0, 0.01, n)
    ec = (220.0 + rng.normal(0.0, 1.5, n)) * ec_scale + ec_offset
    t_water = 9.0 + rng.normal(0.0, 0.03, n)
    turb = (0.05 + rng.normal(0.0, 0.002, n)) * turb_scale
    label = np.zeros(n, dtype=bool)

    # Два синтетических сброса
    for s, e in ((80, 96), (220, 238)):
        ph[s:e] -= 0.45
        ec[s:e] += 45.0 * ec_scale
        turb[s:e] += 0.08 * turb_scale
        label[s:e] = True

    return pd.DataFrame(
        {"ph": ph, "ec": ec, "t_water": t_water, "turb": turb, "label": label},
        index=idx,
    )


def test_normalized_features_are_scale_and_shift_invariant():
    df_us = _make_synthetic_water(n=300, seed=11, ec_scale=1.0, turb_scale=1.0, ec_offset=0.0)
    # Имитируем другие единицы (мкСм/см -> мСм/см, т.е. x0.001) и сдвиг базового уровня
    df_ms = _make_synthetic_water(n=300, seed=11, ec_scale=0.001, turb_scale=25.0, ec_offset=0.0)
    df_shift = _make_synthetic_water(n=300, seed=11, ec_scale=0.001, turb_scale=25.0, ec_offset=12.5)

    eps_us = noise_eps(df_us, CHANNELS, window=30)
    eps_ms = noise_eps(df_ms, CHANNELS, window=30)
    eps_shift = noise_eps(df_shift, CHANNELS, window=30)

    X_us = build_event_features(df_us, eps=eps_us)
    X_ms = build_event_features(df_ms, eps=eps_ms)
    X_shift = build_event_features(df_shift, eps=eps_shift)

    assert list(X_us.columns) == list(EVENT_FEATURE_NAMES)
    pd.testing.assert_frame_equal(X_us, X_ms, check_exact=False, atol=1e-9, rtol=1e-9)
    pd.testing.assert_frame_equal(X_us, X_shift, check_exact=False, atol=1e-8, rtol=1e-8)

    # И без явного eps (причинный расчёт шкалы внутри build_event_features) инвариантность сохраняется
    X_us_auto = build_event_features(df_us, eps=None)
    X_ms_auto = build_event_features(df_ms, eps=None)
    pd.testing.assert_frame_equal(X_us_auto, X_ms_auto, check_exact=False, atol=1e-9, rtol=1e-9)


def test_event_features_are_strictly_causal():
    df = _make_synthetic_water(n=200, seed=3)
    eps = noise_eps(df, CHANNELS, window=30)

    t0 = 110
    df_mut = df.copy()
    df_mut.iloc[t0 + 1 :, df_mut.columns.get_loc("ph")] = 14.0
    df_mut.iloc[t0 + 1 :, df_mut.columns.get_loc("ec")] = 9999.0
    df_mut.iloc[t0 + 1 :, df_mut.columns.get_loc("turb")] = 50.0

    X_orig = build_event_features(df, eps=eps)
    X_mut = build_event_features(df_mut, eps=eps)
    pd.testing.assert_frame_equal(X_orig.iloc[: t0 + 1], X_mut.iloc[: t0 + 1])

    # То же самое при eps=None (без утечки из будущего через оценку шума)
    X_orig_auto = build_event_features(df, eps=None)
    X_mut_auto = build_event_features(df_mut, eps=None)
    pd.testing.assert_frame_equal(X_orig_auto.iloc[: t0 + 1], X_mut_auto.iloc[: t0 + 1])


def test_event_detector_lgbm_fit_predict_and_score_events(tmp_path):
    train_df = _make_synthetic_water(n=800, seed=21, ec_scale=1.0)
    # Добавляем больше событий в обучающий ряд
    for s in (350, 480, 620):
        train_df.iloc[s : s + 15, train_df.columns.get_loc("ph")] -= 0.4
        train_df.iloc[s : s + 15, train_df.columns.get_loc("ec")] += 40.0
        train_df.iloc[s : s + 15, train_df.columns.get_loc("label")] = True

    test_df = _make_synthetic_water(n=450, seed=99, ec_scale=0.001, turb_scale=10.0)
    train_eps = noise_eps(train_df, CHANNELS, window=30)
    test_eps = noise_eps(test_df, CHANNELS, window=30)

    X_tr = build_event_features(train_df, eps=train_eps)
    y_tr = train_df["label"].to_numpy(dtype=bool)

    det = EventDetectorLGBM(n_estimators=40, min_child_samples=10, consec=2, n_folds=3, random_state=42)
    det.fit(X_tr, y_tr)

    assert 0.0 < det.threshold_ < 1.0
    assert len(det.top_features(5)) == 5

    proba = det.predict_proba(build_event_features(test_df, eps=test_eps))
    assert proba.shape == (len(test_df),)
    assert np.all((proba >= 0.0) & (proba <= 1.0))

    alarm = det.predict_alarm(test_df, eps=test_eps)
    assert alarm.dtype == bool
    assert alarm.shape == (len(test_df),)

    metrics = score_events(alarm, test_df["label"].to_numpy(dtype=bool), test_df.index, tol=10)
    assert metrics.n_events == 2
    assert metrics.detected == 2
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.false_alarms == 0

    model_path = det.save(tmp_path / "event_det.joblib")
    loaded = EventDetectorLGBM.load(model_path)
    np.testing.assert_array_equal(alarm, loaded.predict_alarm(test_df, eps=test_eps))
