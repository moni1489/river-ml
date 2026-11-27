import json

import numpy as np
import pandas as pd
import pytest

from riverml.alarm.levels import AlarmConfig, AlarmMachine
from riverml.datasets.load import load_gecco
from riverml.detect.evaluate import score_events, segments, tune
from riverml.detect.mad import MadDetector, MadParams, run_detector
from riverml.schemas import EdgeState, Event, Level, export_schemas

CH = ("ph", "ec")


def _series(n=400, step_at=None, rng=np.random.default_rng(0)):
    ph = 7.1 + rng.normal(0, 0.01, n)
    ec = 450 + rng.normal(0, 3, n)
    if step_at is not None:
        ph[step_at:] -= 1.2
        ec[step_at:] += 150
    return np.column_stack([ph, ec])


def test_constant_signal_no_false_alarm():
    v = np.column_stack([np.full(300, 7.0), np.full(300, 450.0)])  # MAD == 0 → защищает только eps
    assert (run_detector(v, CH, MadParams()) == 0).all()


def test_step_triggers_alarm_fast():
    v = _series(step_at=200)
    st = run_detector(v, CH, MadParams())
    assert (st[:200] < 2).all()
    assert st[200] == 2  # два канала сразу → тревога на первом же замере


def test_single_channel_needs_consec():
    v = _series()
    v[200:, 0] -= 1.0  # только pH
    st = run_detector(v, CH, MadParams(consec=3))
    assert st[200] == 1 and st[201] == 1 and st[202] == 2


def test_rebaseline_after_max_freeze():
    v = _series(step_at=100, n=300)
    st = run_detector(v, CH, MadParams(max_freeze=50))
    assert (st[100:150] == 2).all()
    assert (st[200:] == 0).all()  # новая база принята


def test_nan_is_skipped():
    det = MadDetector(MadParams(), CH)
    for row in _series(60):
        det.update(dict(zip(CH, row)))
    assert det.update({"ph": float("nan"), "ec": None}).state is EdgeState.NORMAL


def test_segments_and_scoring():
    lab = np.zeros(100, bool); lab[20:30] = True; lab[60:70] = True
    alarm = np.zeros(100, bool); alarm[22:26] = True; alarm[90] = True
    assert segments(lab) == [(20, 29), (60, 69)]
    idx = pd.date_range("2026-01-01", periods=100, freq="1min", tz="UTC")
    m = score_events(alarm, lab, idx, tol=2)
    assert (m.n_events, m.detected, m.false_alarms) == (2, 1, 1)
    assert m.median_latency_samples == 2


@pytest.fixture
def gecco_dir(tmp_path):
    rng = np.random.default_rng(1)
    n = 3000
    t = pd.date_range("2019-01-01", periods=n, freq="1min")
    ph = 8.3 + rng.normal(0, 0.01, n); leit = 0.04 + rng.normal(0, 0.0005, n)
    ev = np.zeros(n, bool)
    for s in (500, 1500, 2500):
        ph[s:s + 30] -= 0.3; leit[s:s + 30] += 0.01; ev[s:s + 30] = True
    d = tmp_path / "gecco2019"; d.mkdir()
    pd.DataFrame({"Time": t, "Tp": 10.0, "Cl": 0.1, "pH": ph, "Redox": 750, "Leit": leit,
                  "Trueb": 0.02, "EVENT": ev}).to_csv(d / "gecco2019_all_water_quality.csv", index=False)
    return d


def test_gecco_loader_and_tune(gecco_dir):
    df = load_gecco(gecco_dir)
    assert list(df.columns) == ["ph", "ec", "t_water", "turb", "label"]
    assert df.label.sum() == 90
    p = MadParams(eps={"ph": 0.02, "ec": 0.001, "t_water": 0.05, "turb": 0.01})
    grid, best = tune(df, ("ph", "ec"), p, ks=(3.0, 5.0), consecs=(1, 3))
    assert len(grid) == 12
    assert set(grid["max_freeze"]) == {30, 60, 120}
    assert best.max_freeze in {30, 60, 120}
    assert grid.recall.max() == 1.0


def test_alarm_escalation_and_hysteresis():
    m = AlarmMachine(AlarmConfig(yellow_s=10, orange_s=60, exit_s=120))
    lv = [m.update(t, 2, 1.5).level for t in range(0, 61, 5)]
    assert lv[0] is Level.GREEN and lv[2] is Level.YELLOW and lv[-1] is Level.ORANGE
    assert m.update(100, 0, 0).level is Level.ORANGE          # ещё не прошло exit_s
    assert m.update(181, 0, 0).level is Level.ORANGE
    assert m.update(221, 0, 0).level is Level.YELLOW          # −1 уровень за exit_s
    assert m.update(342, 0, 0).level is Level.GREEN


def test_washout_downgrades_orange_only():
    m = AlarmMachine(AlarmConfig(yellow_s=0, orange_s=0, red_s=0))
    o = m.update(0, 2, 1.0, rain_mm_24h=12)
    assert o.raw_level is Level.ORANGE and o.level is Level.YELLOW and o.downgraded
    o = m.update(1, 2, 5.0, rain_mm_24h=12)
    assert o.level is Level.RED and not o.downgraded


def test_schemas_export_and_event_roundtrip(tmp_path):
    assert len(export_schemas(tmp_path)) == 4
    ev = Event(event_id="e1", node="post-1", ts=1.0, level=Level.ORANGE, event_type="acid",
               proba={"acid": 0.8}, model_version="rules-0")
    d = json.loads(ev.model_dump_json(by_alias=True))
    assert d["schema"] == "event.v1"
    assert Event.model_validate(d).level is Level.ORANGE


def test_gecco2019_columns_and_quantized_eps(tmp_path):
    from riverml.detect.evaluate import noise_eps

    d = tmp_path / "gecco2019"; d.mkdir(); (d / "ResourcePackage").mkdir()
    t = pd.date_range("2017-07-01", periods=500, freq="1min")
    ph = np.round(8.6 + np.random.default_rng(3).normal(0, 0.003, 500), 2)  # квантованный pH
    pd.DataFrame({"Time": t, "Tp": 6.94, "pH": ph, "Cond": 0.0209, "Turb": 0.12, "SAC": 3.5, "PFM": 43.0,
                  "Event": "FALSE"}).to_csv(d / "5_gecco2019_all_water_quality.csv")
    pd.DataFrame({"x": [1]}).to_csv(d / "ResourcePackage" / "junk.csv")
    df = load_gecco(d)
    assert len(df) == 500 and df.ph.notna().all()
    eps = noise_eps(df, ("ph", "ec", "t_water"))
    assert set(eps) == {"ph"}            # константные каналы выброшены
    assert eps["ph"] >= 0.01 - 1e-9      # не меньше шага квантования
