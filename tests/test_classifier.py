"""Тесты пайплайна классификации (`scripts/synth_sessions.py` и `riverml.models.classifier`)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.synth_sessions import CLASSES, generate_sessions  # noqa: E402
from riverml.models.classifier import (  # noqa: E402
    CLASS_NAMES,
    load_classifier,
    load_sessions_dataset,
    predict_proba,
    train_and_evaluate,
)
from riverml.schemas import EventType  # noqa: E402


def test_boundary_windows_dropped_and_groupkfold_disjoint(tmp_path: Path):
    sess_dir = tmp_path / "sessions"
    generate_sessions(sess_dir, per_class=2, seed=123)

    ds = load_sessions_dataset(sess_dir, step_s=5.0, window_s=60.0)
    assert ds.n_sessions == len(CLASSES) * 2
    assert ds.n_dropped_boundary > 0

    # Проверка, что ни одно окно [ts - 60, ts] не пересекает границы меток
    by_sess: dict[str, list] = {}
    for s in ds.samples:
        by_sess.setdefault(s.session_id, []).append(s)

    for sid, sess_samples in by_sess.items():
        labels = [
            json.loads(line)
            for line in (sess_dir / sid / "labels.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # Переходные границы: t0 каждого интервала (и t1 если он не равен концу сессии)
        max_ts = max(s.ts for s in sess_samples)
        boundaries = sorted({float(b) for lb in labels for b in (lb["t0"], lb["t1"]) if float(b) <= max_ts})
        for s in sess_samples:
            w0, w1 = s.ts - 60.0, s.ts
            assert not any(w0 + 1e-9 < b <= w1 + 1e-9 for b in boundaries), (
                f"Окно [{w0}, {w1}] в {sid} пересекает границу меток {boundaries}"
            )

    # Проверка GroupKFold: session_id не пересекаются между train и test
    gkf = GroupKFold(n_splits=2)
    for tr_idx, te_idx in gkf.split(ds.X, ds.y, ds.groups):
        tr_groups = set(ds.groups[tr_idx])
        te_groups = set(ds.groups[te_idx])
        assert tr_groups.isdisjoint(te_groups)


def test_train_evaluate_and_predict_proba(tmp_path: Path):
    sess_dir = tmp_path / "sessions"
    generate_sessions(sess_dir, per_class=2, seed=7)

    model_path = tmp_path / "exports" / "models" / "classifier.pkl"
    card_path = tmp_path / "exports" / "model_card.json"

    card = train_and_evaluate(
        sess_dir,
        out_model=model_path,
        out_card=card_path,
        rules_config=ROOT / "configs" / "rules.yaml",
        n_splits=2,
    )

    assert model_path.exists()
    assert card_path.exists()

    best = card["best_model"]
    assert best in ("rules", "lgbm", "catboost")
    assert card["metrics"][best]["macro_f1"] > 0.8
    assert card["dataset"]["n_dropped_boundary"] > 0
    assert card["confusion_matrix"]["labels"] == list(CLASS_NAMES)

    loaded = load_classifier(model_path)
    ds = load_sessions_dataset(sess_dir, step_s=5.0, window_s=60.0)

    # Проверка predict_proba на WindowFeatures
    acid_sample = next(s for s in ds.samples if s.cls == "acid" and s.conc == "high")
    proba_wf = predict_proba(acid_sample.wf, loaded)
    assert isinstance(proba_wf, dict)
    assert all(isinstance(k, EventType) for k in proba_wf)
    assert math.isclose(sum(proba_wf.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert all(0.0 <= v <= 1.0 for v in proba_wf.values())
    assert max(proba_wf, key=lambda k: proba_wf[k]) is EventType.ACID

    # Проверка predict_proba на Mapping[str, float | None]
    proba_map = predict_proba(
        {
            "delta_ph": 0.0,
            "delta_ec25": 0.0,
            "baseline_ec25": 400.0,
            "delta_t_water": 6.5,
            "max_abs_delta_t_water": 6.5,
            "slope_t_water": 0.05,
        },
        loaded,
    )
    assert isinstance(proba_map, dict)
    assert all(isinstance(k, EventType) for k in proba_map)
    assert math.isclose(sum(proba_map.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert np.isfinite(list(proba_map.values())).all()
    assert max(proba_map, key=lambda k: proba_map[k]) is EventType.WARM
