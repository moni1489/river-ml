import numpy as np
import pandas as pd
import pytest

from riverml.detect.mad import MadParams, run_detector
from riverml.models.baseline import (
    LGBMDiurnalBaseline,
    SeasonalBaseline,
    build_diurnal_features,
)


def _make_diurnal_df(
    start: str = "2024-06-01",
    days: int = 12,
    seed: int = 0,
    anomaly_days: tuple[int, ...] = (),
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 96
    idx = pd.date_range(start, periods=n, freq="15min", tz="UTC").as_unit("ns")
    mst_hour = (idx.hour - 7) % 24 + idx.minute / 60.0
    # Фотосинтез и дневной прогрев с пиком около 14:00 MST (макс. скорость роста утром 08-14)
    phase = 2.0 * np.pi * (mst_hour - 8.0) / 24.0
    ph = 8.2 + 0.35 * np.sin(phase) + rng.normal(0.0, 0.008, n)
    t_water = 12.0 + 3.0 * np.sin(phase) + rng.normal(0.0, 0.04, n)
    ec = 420.0 + rng.normal(0.0, 1.5, n)
    turb = 1.5 + rng.normal(0.0, 0.05, n)
    label = np.zeros(n, dtype=bool)

    for d in anomaly_days:
        s = d * 96 + 40
        e = s + 12
        ph[s:e] -= 0.6
        t_water[s:e] += 2.5
        label[s:e] = True

    return pd.DataFrame(
        {"ph": ph, "ec": ec, "t_water": t_water, "turb": turb, "label": label},
        index=idx,
    )


def test_build_diurnal_features_is_strictly_causal():
    df = _make_diurnal_df(days=4, seed=1)
    feats_orig = build_diurnal_features(df, "ph")

    t0 = 150
    df_mut = df.copy()
    # Меняем сам целевой канал в t0 и в будущем t > t0
    df_mut.iloc[t0, df_mut.columns.get_loc("ph")] = 99.0
    df_mut.iloc[t0 + 1 :, df_mut.columns.get_loc("ph")] = -50.0
    feats_mut = build_diurnal_features(df_mut, "ph")

    # В момент t0 ни один признак целевого канала не должен измениться
    pd.testing.assert_series_equal(feats_orig.iloc[t0], feats_mut.iloc[t0])


def test_models_train_only_on_normal_labels():
    train = _make_diurnal_df(days=10, seed=2)
    # Портим размеченные аномалии экстремальными выбросами — обучение должно их игнорировать
    bad_mask = np.zeros(len(train), dtype=bool)
    bad_mask[200:350] = True
    train.loc[bad_mask, "label"] = True
    train.loc[bad_mask, "ph"] = 2.0
    train.loc[bad_mask, "t_water"] = 85.0

    test = _make_diurnal_df(start="2024-06-15", days=5, seed=3)

    seas = SeasonalBaseline().fit(train)
    lgbm = LGBMDiurnalBaseline(n_estimators=60, random_state=42).fit(train)

    p_seas = seas.predict(test)
    p_lgbm = lgbm.predict(test)

    assert (test["ph"] - p_seas["ph"]).abs().mean() < 0.05
    assert (test["t_water"] - p_seas["t_water"]).abs().mean() < 0.35
    assert (test["ph"] - p_lgbm["ph"]).abs().mean() < 0.03
    assert (test["t_water"] - p_lgbm["t_water"]).abs().mean() < 0.25


def test_residuals_reduce_spread_and_false_alarms():
    train = _make_diurnal_df(days=14, seed=10)
    test = _make_diurnal_df(start="2024-06-20", days=6, seed=11)

    seas = SeasonalBaseline().fit(train)
    lgbm = LGBMDiurnalBaseline(n_estimators=80, random_state=42).fit(train)

    res_seas = seas.residuals(test)
    res_lgbm = lgbm.residuals(test)

    # Разброс на остатках существенно ниже, чем на исходном суточном цикле
    assert res_seas["ph"].std() < 0.2 * test["ph"].std()
    assert res_seas["t_water"].std() < 0.2 * test["t_water"].std()
    assert res_lgbm["ph"].std() < 0.15 * test["ph"].std()
    assert res_lgbm["t_water"].std() < 0.15 * test["t_water"].std()

    # Нецелевые каналы (ec, turb) остаются без изменений
    pd.testing.assert_series_equal(res_seas["ec"], test["ec"])
    pd.testing.assert_series_equal(res_lgbm["turb"], test["turb"])

    # При фиксированном чувствительном eps сырой ряд ложно срабатывает, а остатки — нет
    channels = ("ph", "ec", "t_water", "turb")
    params = MadParams(
        window=30,
        k=4.0,
        consec=3,
        min_channels=2,
        max_freeze=600,
        eps={"ph": 0.02, "ec": 5.0, "t_water": 0.06, "turb": 0.1},
    )
    raw_alarms = int((run_detector(test[list(channels)].to_numpy(float), channels, params) == 2).sum())
    seas_alarms = int((run_detector(res_seas[list(channels)].to_numpy(float), channels, params) == 2).sum())
    lgbm_alarms = int((run_detector(res_lgbm[list(channels)].to_numpy(float), channels, params) == 2).sum())

    assert raw_alarms > 0
    assert seas_alarms < raw_alarms
    assert lgbm_alarms < raw_alarms


def test_lgbm_feature_importances_and_validation():
    train = _make_diurnal_df(days=6, seed=7)
    lgbm = LGBMDiurnalBaseline(n_estimators=30, random_state=0).fit(train)

    assert set(lgbm.feature_importances_) == {"ph", "t_water"}
    top_ph = lgbm.top_features("ph", n=5)
    assert len(top_ph) == 5
    assert "t_water" in lgbm.feature_importances_["ph"]
    assert "t_water" not in lgbm.feature_importances_["t_water"]

    with pytest.raises(RuntimeError):
        LGBMDiurnalBaseline().predict(train)

    with pytest.raises(ValueError):
        SeasonalBaseline(slot_minutes=17)

    bad_idx = train.reset_index(drop=True)
    with pytest.raises(TypeError):
        build_diurnal_features(bad_idx, "ph")
