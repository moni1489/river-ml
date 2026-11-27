"""Пайплайн обучения и сравнения классификаторов событий на окнах 60 с.

Сравнивает:
  - `rules`: `RuleClassifier` поверх `WindowFeatures`;
  - `lgbm`: `lightgbm.LGBMClassifier`;
  - `catboost`: `catboost.CatBoostClassifier`.

Валидация строго по `GroupKFold(session_id)`, окна на границах меток исключаются.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from riverml.detect.mad import MadDetector, MadParams
from riverml.features.window import CHANNELS, FeatureWindow, WindowFeatures, compute_ec25
from riverml.models.rules import RuleClassifier
from riverml.schemas import CameraFeatures, EdgeState, EventType, Telemetry

CLASS_NAMES: tuple[str, ...] = (
    EventType.NORMAL.value,
    EventType.ACID.value,
    EventType.ALKALI.value,
    EventType.SALT.value,
    EventType.TURBID.value,
    EventType.COLOR.value,
    EventType.FOAM.value,
    EventType.WARM.value,
)
ANOMALY_CLASSES: tuple[str, ...] = tuple(c for c in CLASS_NAMES if c != EventType.NORMAL.value)

FEATURE_NAMES: tuple[str, ...] = (
    *(f"delta_{ch}" for ch in CHANNELS),
    *(f"slope_{ch}" for ch in CHANNELS),
    *(f"max_abs_delta_{ch}" for ch in CHANNELS),
    *(f"baseline_{ch}" for ch in CHANNELS),
    "current_dE",
    "current_foam_frac",
    "current_turbidity",
    "rel_delta_ec25",
    "rel_max_abs_delta_ec25",
    "rel_slope_ec25",
)

FEATURE_LABELS_RU: dict[str, str] = {
    "delta_ph": "ΔpH",
    "delta_ec25": "ΔEC25 (мкСм/см)",
    "delta_t_water": "ΔT воды (°C)",
    "delta_dE": "Δ цвета воды (ΔE)",
    "delta_turbidity": "Δ мутности",
    "delta_foam_frac": "Δ доли пены",
    "slope_ph": "скорость изменения pH",
    "slope_ec25": "скорость изменения EC25",
    "slope_t_water": "скорость изменения T воды",
    "slope_dE": "скорость изменения цвета (ΔE)",
    "slope_turbidity": "скорость изменения мутности",
    "slope_foam_frac": "скорость изменения доли пены",
    "max_abs_delta_ph": "пиковое |ΔpH|",
    "max_abs_delta_ec25": "пиковое |ΔEC25| (мкСм/см)",
    "max_abs_delta_t_water": "пиковое |ΔT воды| (°C)",
    "max_abs_delta_dE": "пиковое |Δ цвета воды|",
    "max_abs_delta_turbidity": "пиковая |Δ мутности|",
    "max_abs_delta_foam_frac": "пиковая |Δ доли пены|",
    "baseline_ph": "базовый pH",
    "baseline_ec25": "базовый EC25 (мкСм/см)",
    "baseline_t_water": "базовая T воды (°C)",
    "baseline_dE": "базовый ΔE",
    "baseline_turbidity": "базовая мутность",
    "baseline_foam_frac": "базовая доля пены",
    "current_dE": "ΔE цвета воды",
    "current_foam_frac": "доля пены",
    "current_turbidity": "мутность",
    "rel_delta_ec25": "отн. ΔEC25",
    "rel_max_abs_delta_ec25": "пиковое отн. |ΔEC25|",
    "rel_slope_ec25": "отн. скорость изменения EC25",
}


@dataclass
class WindowSample:
    """Одно валидное 60-секундное окно из размеченной сессии."""

    session_id: str
    ts: float
    cls: str
    conc: str | None
    wf: WindowFeatures
    features: dict[str, float]


@dataclass
class SessionDataset:
    """Табличный датасет окон с метаданными отбраковки переходных окон."""

    samples: list[WindowSample]
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    conc: np.ndarray
    n_sessions: int
    n_dropped_boundary: int
    n_skipped_warmup: int


def _safe_float(val: Any) -> float:
    if val is None:
        return float("nan")
    f = float(val)
    return f if math.isfinite(f) else float("nan")


def _safe_ratio(num: float, denom: float) -> float:
    if not (math.isfinite(num) and math.isfinite(denom)) or denom <= 0.0:
        return float("nan")
    return num / denom


def extract_feature_dict(features: WindowFeatures | Mapping[str, float | None]) -> dict[str, float]:
    """Извлекает детерминированный словарь табличных признаков из `WindowFeatures` или `Mapping`."""
    row: dict[str, float] = {}
    if isinstance(features, WindowFeatures):
        for ch in CHANNELS:
            row[f"delta_{ch}"] = _safe_float(features.delta.get(ch))
            row[f"slope_{ch}"] = _safe_float(features.slope.get(ch))
            row[f"max_abs_delta_{ch}"] = _safe_float(features.max_abs_delta.get(ch))
            row[f"baseline_{ch}"] = _safe_float(features.baseline.get(ch))

        row["current_dE"] = _safe_float(features.current.get("dE"))
        row["current_foam_frac"] = _safe_float(features.current.get("foam_frac"))
        row["current_turbidity"] = _safe_float(features.current.get("turbidity"))
    elif isinstance(features, Mapping):
        for name in FEATURE_NAMES:
            row[name] = _safe_float(features.get(name))

        # Совместимость с краткими именами из RuleClassifier
        if not math.isfinite(row["baseline_ec25"]) and "base_ec25" in features:
            row["baseline_ec25"] = _safe_float(features.get("base_ec25"))
        if not math.isfinite(row["current_dE"]) and "dE" in features:
            row["current_dE"] = _safe_float(features.get("dE"))
        if not math.isfinite(row["current_foam_frac"]) and "foam_frac" in features:
            row["current_foam_frac"] = _safe_float(features.get("foam_frac"))
        if not math.isfinite(row["current_turbidity"]) and "turbidity" in features:
            row["current_turbidity"] = _safe_float(features.get("turbidity"))
    else:
        raise TypeError(f"Ожидался WindowFeatures или Mapping, получен {type(features)!r}")

    if not math.isfinite(row.get("rel_delta_ec25", float("nan"))):
        row["rel_delta_ec25"] = _safe_ratio(row["delta_ec25"], row["baseline_ec25"])
    if not math.isfinite(row.get("rel_max_abs_delta_ec25", float("nan"))):
        row["rel_max_abs_delta_ec25"] = _safe_ratio(row["max_abs_delta_ec25"], row["baseline_ec25"])
    if not math.isfinite(row.get("rel_slope_ec25", float("nan"))):
        row["rel_slope_ec25"] = _safe_ratio(row["slope_ec25"], row["baseline_ec25"])

    return {name: row.get(name, float("nan")) for name in FEATURE_NAMES}


@dataclass(frozen=True)
class _LabelInterval:
    t0: float
    t1: float
    cls: str
    conc: str | None


def _load_labels(path: Path) -> list[_LabelInterval]:
    intervals: list[_LabelInterval] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        t0 = float(obj["t0"])
        t1 = float(obj["t1"])
        if t1 < t0:
            t0, t1 = t1, t0
        intervals.append(
            _LabelInterval(
                t0=t0,
                t1=t1,
                cls=str(obj["cls"]),
                conc=(str(obj["conc"]) if obj.get("conc") is not None else None),
            )
        )
    intervals.sort(key=lambda iv: (iv.t0, iv.t1))
    return intervals


def _label_at(ts: float, intervals: Sequence[_LabelInterval]) -> tuple[str, str | None]:
    for iv in intervals:
        if iv.t0 - 1e-9 <= ts < iv.t1 - 1e-9:
            return iv.cls, iv.conc
    return EventType.NORMAL.value, None


def _transition_boundaries(intervals: Sequence[_LabelInterval], t_end: float) -> list[float]:
    pts = sorted({b for iv in intervals for b in (iv.t0, iv.t1)})
    transitions: list[float] = []
    eps = 1e-4
    for b in pts:
        if b >= t_end - 1e-9:
            # Граница конца записи не считается переходом, если после неё нет данных
            continue
        left = _label_at(b - eps, intervals)
        right = _label_at(b + eps, intervals)
        if left != right:
            transitions.append(b)
    return transitions


def _window_label(
    w0: float,
    w1: float,
    intervals: Sequence[_LabelInterval],
    transitions: Sequence[float],
) -> tuple[str, str | None] | None:
    """Возвращает `(cls, conc)` для окна `[w0, w1]` или `None`, если окно пересекает границу меток."""
    for b in transitions:
        if w0 + 1e-9 < b <= w1 + 1e-9:
            return None
    mid = 0.5 * (w0 + w1)
    lbl_start = _label_at(w0 + 1e-4, intervals)
    lbl_mid = _label_at(mid, intervals)
    lbl_end = _label_at(w1 - 1e-4, intervals)
    if lbl_start != lbl_mid or lbl_mid != lbl_end:
        return None
    return lbl_mid


def _load_session_stream(sdir: Path) -> list[tuple[float, int, str, Telemetry | CameraFeatures]]:
    items: list[tuple[float, int, str, Telemetry | CameraFeatures]] = []

    def _read(path: Path, kind: str, order: int) -> None:
        if not path.exists():
            return
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj.pop("topic", None)
            if kind == "telemetry":
                msg: Telemetry | CameraFeatures = Telemetry.model_validate(obj)
                ts = float(msg.recv_ts if msg.recv_ts is not None else msg.ts)
            else:
                msg = CameraFeatures.model_validate(obj)
                ts = float(msg.recv_ts)
            items.append((ts, order, kind, msg))

    _read(sdir / "telemetry.jsonl", "telemetry", 0)
    _read(sdir / "camera.jsonl", "camera", 1)
    items.sort(key=lambda item: (item[0], item[1]))
    return items


def load_sessions_dataset(
    sessions_dir: Path | str,
    *,
    step_s: float = 5.0,
    window_s: float = 60.0,
    baseline_s: float = 120.0,
    buffer_s: float = 300.0,
) -> SessionDataset:
    """Прогоняет сессии через `FeatureWindow` (шаг `step_s`, окно `window_s`) и строит датасет."""
    root = Path(sessions_dir)
    if not root.exists():
        raise FileNotFoundError(f"Папка сессий не найдена: {root}")

    session_dirs = sorted(
        p for p in root.iterdir() if p.is_dir() and (p / "telemetry.jsonl").exists() and (p / "labels.jsonl").exists()
    )
    if not session_dirs:
        raise ValueError(f"В {root} не найдено ни одной сессии с telemetry.jsonl и labels.jsonl")

    samples: list[WindowSample] = []
    n_dropped_boundary = 0
    n_skipped_warmup = 0

    for sdir in session_dirs:
        sid = sdir.name
        stream = _load_session_stream(sdir)
        if not stream:
            continue
        intervals = _load_labels(sdir / "labels.jsonl")
        t_start = stream[0][0]
        t_end = stream[-1][0]
        transitions = _transition_boundaries(intervals, t_end)

        fw = FeatureWindow(buffer_s=buffer_s, feature_s=window_s, baseline_s=baseline_s)
        det = MadDetector(
            MadParams(window=30, k=4.0, consec=3, min_channels=2, max_freeze=10_000),
            ("ph", "ec", "t_water", "turb"),
        )

        last_tel: Telemetry | None = None
        last_cam: CameraFeatures | None = None
        idx = 0
        n_items = len(stream)
        t_cur = t_start

        while t_cur <= t_end + 1e-9:
            while idx < n_items and stream[idx][0] <= t_cur + 1e-9:
                _, _, kind, msg = stream[idx]
                if kind == "telemetry":
                    fw.push_telemetry(msg)  # type: ignore[arg-type]
                    last_tel = msg  # type: ignore[assignment]
                else:
                    fw.push_camera(msg)  # type: ignore[arg-type]
                    last_cam = msg  # type: ignore[assignment]
                idx += 1

            det_sample: dict[str, float | None] = {}
            if last_tel is not None:
                det_sample["ph"] = last_tel.ph
                det_sample["ec"] = compute_ec25(last_tel.ec_us_cm, last_tel.ec25_us_cm, last_tel.t_water_c)
                det_sample["t_water"] = last_tel.t_water_c
            if last_cam is not None:
                det_sample["turb"] = last_cam.turbidity

            det_step = det.update(det_sample)
            win_state = det_step.state
            if win_state is EdgeState.NORMAL and last_cam is not None:
                if last_cam.dE > 6.0 or last_cam.foam_frac > 0.015:
                    win_state = EdgeState.SUSPECT

            wf = fw.compute(t_cur, state=win_state)

            w0 = t_cur - window_s
            if w0 < t_start - 1e-9:
                n_skipped_warmup += 1
            else:
                lbl = _window_label(w0, t_cur, intervals, transitions)
                if lbl is None:
                    n_dropped_boundary += 1
                else:
                    cls_name, conc_name = lbl
                    if cls_name in CLASS_NAMES:
                        feat_dict = extract_feature_dict(wf)
                        samples.append(
                            WindowSample(
                                session_id=sid,
                                ts=t_cur,
                                cls=cls_name,
                                conc=conc_name,
                                wf=wf,
                                features=feat_dict,
                            )
                        )
            t_cur += step_s

    if not samples:
        raise ValueError(f"После фильтрации границ в {root} не осталось ни одного валидного окна")

    X = pd.DataFrame([s.features for s in samples], columns=list(FEATURE_NAMES), dtype=np.float64)
    y = np.asarray([s.cls for s in samples], dtype=object)
    groups = np.asarray([s.session_id for s in samples], dtype=object)
    conc = np.asarray([s.conc if s.conc is not None else "" for s in samples], dtype=object)

    return SessionDataset(
        samples=samples,
        X=X,
        y=y,
        groups=groups,
        conc=conc,
        n_sessions=len(session_dirs),
        n_dropped_boundary=n_dropped_boundary,
        n_skipped_warmup=n_skipped_warmup,
    )


def _rules_proba_row(clf: RuleClassifier, wf: WindowFeatures) -> np.ndarray:
    best, raw_proba = clf.classify(wf)
    vec = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    cls_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
    if best is EventType.UNKNOWN:
        vec[cls_idx[EventType.NORMAL.value]] = 1.0
        return vec
    for et, p in raw_proba.items():
        name = EventType.NORMAL.value if et is EventType.UNKNOWN else et.value
        if name in cls_idx:
            vec[cls_idx[name]] += float(p)
    s = float(vec.sum())
    if s <= 0.0:
        vec[cls_idx[EventType.NORMAL.value]] = 1.0
    else:
        vec /= s
    return vec


def _align_proba(raw_proba: np.ndarray, estimator_classes: Sequence[Any]) -> np.ndarray:
    out = np.zeros((raw_proba.shape[0], len(CLASS_NAMES)), dtype=np.float64)
    cls_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
    for j, c in enumerate(estimator_classes):
        key = str(c)
        if key in cls_idx:
            out[:, cls_idx[key]] = raw_proba[:, j]
    row_sums = out.sum(axis=1, keepdims=True)
    bad = row_sums[:, 0] <= 0.0
    if np.any(bad):
        out[bad, 0] = 1.0
        row_sums = out.sum(axis=1, keepdims=True)
    out /= row_sums
    return out


def _make_lgbm(random_state: int = 42) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=120,
        learning_rate=0.06,
        num_leaves=15,
        min_child_samples=10,
        subsample_for_bin=5000,
        random_state=random_state,
        n_jobs=1,
        verbose=-1,
    )


def _make_catboost(random_state: int = 42) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=100,
        learning_rate=0.08,
        depth=4,
        random_seed=random_state,
        thread_count=-1,
        verbose=0,
        allow_writing_files=False,
    )


def _evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    conc: np.ndarray,
) -> dict[str, Any]:
    labels = list(CLASS_NAMES)
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    per_cls = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_f1 = {cls: round(float(val), 6) for cls, val in zip(labels, per_cls)}
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    low_mask = conc == "low"
    if np.any(low_mask):
        low_labels = list(ANOMALY_CLASSES)
        low_y_true = y_true[low_mask]
        low_y_pred = y_pred[low_mask]
        low_f1 = float(f1_score(low_y_true, low_y_pred, labels=low_labels, average="macro", zero_division=0))
        low_per = f1_score(low_y_true, low_y_pred, labels=low_labels, average=None, zero_division=0)
        low_per_class = {cls: round(float(val), 6) for cls, val in zip(low_labels, low_per)}
        low_acc = float(np.mean(low_y_true == low_y_pred))
    else:
        low_f1 = 0.0
        low_per_class = {}
        low_acc = 0.0

    return {
        "macro_f1": round(macro_f1, 6),
        "low_conc_f1": round(low_f1, 6),
        "low_conc_accuracy": round(low_acc, 6),
        "per_class_f1": per_class_f1,
        "low_conc_per_class_f1": low_per_class,
        "confusion_matrix": cm,
    }


def train_and_evaluate(
    sessions_dir: Path | str,
    *,
    out_model: Path | str = Path("exports/models/classifier.pkl"),
    out_card: Path | str = Path("exports/model_card.json"),
    rules_config: Path | str = Path("configs/rules.yaml"),
    n_splits: int = 4,
    step_s: float = 5.0,
    window_s: float = 60.0,
    random_state: int = 42,
) -> dict[str, Any]:
    """Обучает и сравнивает `rules`, `lgbm`, `catboost` по `GroupKFold`, сохраняет лучшую модель."""
    ds = load_sessions_dataset(sessions_dir, step_s=step_s, window_s=window_s)
    unique_sessions = np.unique(ds.groups)
    effective_splits = min(int(n_splits), len(unique_sessions))
    if effective_splits < 2:
        raise ValueError(f"Для GroupKFold нужно минимум 2 сессии, найдено: {len(unique_sessions)}")

    gkf = GroupKFold(n_splits=effective_splits)
    n_samples = len(ds.samples)
    n_classes = len(CLASS_NAMES)

    oof_proba: dict[str, np.ndarray] = {
        "rules": np.zeros((n_samples, n_classes), dtype=np.float64),
        "lgbm": np.zeros((n_samples, n_classes), dtype=np.float64),
        "catboost": np.zeros((n_samples, n_classes), dtype=np.float64),
    }

    rule_clf = RuleClassifier.from_yaml(rules_config) if Path(rules_config).exists() else RuleClassifier()

    for train_idx, test_idx in gkf.split(ds.X, ds.y, ds.groups):
        # Страховка от пересечения session_id
        assert set(ds.groups[train_idx]).isdisjoint(set(ds.groups[test_idx]))

        X_train = ds.X.iloc[train_idx]
        y_train = ds.y[train_idx]
        X_test = ds.X.iloc[test_idx]

        # 1. Rules
        for i in test_idx:
            oof_proba["rules"][i] = _rules_proba_row(rule_clf, ds.samples[i].wf)

        # 2. LightGBM
        lgbm = _make_lgbm(random_state=random_state)
        lgbm.fit(X_train, y_train)
        oof_proba["lgbm"][test_idx] = _align_proba(lgbm.predict_proba(X_test), lgbm.classes_)

        # 3. CatBoost
        cb = _make_catboost(random_state=random_state)
        cb.fit(X_train, y_train)
        oof_proba["catboost"][test_idx] = _align_proba(cb.predict_proba(X_test), cb.classes_)

    metrics: dict[str, dict[str, Any]] = {}
    for name, proba_mat in oof_proba.items():
        pred_idx = np.argmax(proba_mat, axis=1)
        y_pred = np.asarray([CLASS_NAMES[i] for i in pred_idx], dtype=object)
        metrics[name] = _evaluate_predictions(ds.y, y_pred, ds.conc)

    # Выбор лучшей модели по macro_f1 (при равенстве — low_conc_f1, затем catboost > lgbm > rules)
    tie_pref = {"catboost": 2, "lgbm": 1, "rules": 0}
    best_name = max(
        ("rules", "lgbm", "catboost"),
        key=lambda m: (metrics[m]["macro_f1"], metrics[m]["low_conc_f1"], tie_pref[m]),
    )

    if best_name == "lgbm":
        best_est: Any = _make_lgbm(random_state=random_state)
        best_est.fit(ds.X, ds.y)
    elif best_name == "catboost":
        best_est = _make_catboost(random_state=random_state)
        best_est.fit(ds.X, ds.y)
    else:
        best_est = rule_clf

    model_path = Path(out_model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model_name": best_name,
        "model_version": f"{best_name}-1",
        "estimator": best_est,
        "classes": list(CLASS_NAMES),
        "feature_names": list(FEATURE_NAMES),
    }
    with model_path.open("wb") as f:
        pickle.dump(artifact, f)

    cls_counts = {c: int(np.sum(ds.y == c)) for c in CLASS_NAMES}
    conc_counts = {c: int(np.sum(ds.conc == c)) for c in ("low", "medium", "high")}
    card = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "best_model": best_name,
        "model_version": artifact["model_version"],
        "model_path": str(model_path.as_posix()),
        "classes": list(CLASS_NAMES),
        "features": list(FEATURE_NAMES),
        "dataset": {
            "sessions_dir": str(Path(sessions_dir).as_posix()),
            "n_sessions": ds.n_sessions,
            "n_windows": n_samples,
            "n_dropped_boundary": ds.n_dropped_boundary,
            "n_skipped_warmup": ds.n_skipped_warmup,
            "step_s": step_s,
            "window_s": window_s,
            "cv": f"GroupKFold(n_splits={effective_splits})",
            "class_counts": cls_counts,
            "conc_counts": conc_counts,
        },
        "metrics": metrics,
        "confusion_matrix": {
            "labels": list(CLASS_NAMES),
            "matrix": metrics[best_name]["confusion_matrix"],
        },
    }

    card_path = Path(out_card)
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    return card


def load_classifier(path: Path | str) -> dict[str, Any]:
    """Загружает сохранённый классификатор из pickle-файла."""
    p = Path(path)
    with p.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict) or "estimator" not in obj:
        raise ValueError(f"Некорректный формат модели в {p}")
    return obj


def predict_proba(
    features: WindowFeatures | Mapping[str, float | None],
    model: Mapping[str, Any] | RuleClassifier,
) -> dict[EventType, float]:
    """Возвращает вероятности по `EventType` для одного окна признаков."""
    if isinstance(model, RuleClassifier):
        if isinstance(features, WindowFeatures):
            vec = _rules_proba_row(model, features)
        else:
            best, raw = model.classify(features)
            vec = np.zeros(len(CLASS_NAMES), dtype=np.float64)
            cls_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
            if best is EventType.UNKNOWN:
                vec[cls_idx[EventType.NORMAL.value]] = 1.0
            else:
                for et, p in raw.items():
                    name = EventType.NORMAL.value if et is EventType.UNKNOWN else et.value
                    if name in cls_idx:
                        vec[cls_idx[name]] += float(p)
                vec /= max(float(vec.sum()), 1e-12)
        return {EventType(name): float(vec[i]) for i, name in enumerate(CLASS_NAMES)}

    est = model["estimator"]
    if isinstance(est, RuleClassifier):
        return predict_proba(features, est)

    feat_names: Sequence[str] = model.get("feature_names", FEATURE_NAMES)
    feat_dict = extract_feature_dict(features)
    X_row = pd.DataFrame([[feat_dict[name] for name in feat_names]], columns=list(feat_names), dtype=np.float64)
    raw_proba = np.asarray(est.predict_proba(X_row), dtype=np.float64)
    aligned = _align_proba(raw_proba, est.classes_)[0]
    return {EventType(name): float(aligned[i]) for i, name in enumerate(CLASS_NAMES)}


def _explain_rules(
    feat_dict: Mapping[str, float],
    rule_clf: RuleClassifier,
    *,
    predicted_class: str | EventType | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    cfg = rule_clf.cfg
    target = (
        predicted_class.value
        if isinstance(predicted_class, EventType)
        else (str(predicted_class) if predicted_class is not None else None)
    )

    ph_scale = abs(cfg.acid_delta_ph_max) if target == EventType.ACID.value else cfg.alkali_delta_ph_min
    rule_specs: list[tuple[str, float, float]] = [
        ("delta_ph", feat_dict.get("delta_ph", float("nan")), max(ph_scale, 1e-6)),
        ("rel_delta_ec25", feat_dict.get("rel_delta_ec25", float("nan")), max(cfg.salt_rel_ec25_min, 1e-6)),
        ("delta_turbidity", feat_dict.get("delta_turbidity", float("nan")), max(cfg.turbid_delta_turbidity_min, 1e-6)),
        ("current_dE", feat_dict.get("current_dE", float("nan")), max(cfg.color_de_min, 1e-6)),
        ("current_foam_frac", feat_dict.get("current_foam_frac", float("nan")), max(cfg.foam_frac_min, 1e-6)),
        ("delta_t_water", feat_dict.get("delta_t_water", float("nan")), max(cfg.warm_delta_t_water_min, 1e-6)),
    ]

    directional: list[tuple[str, float, float]] = []
    magnitude: list[tuple[str, float, float]] = []
    for name, val, thresh in rule_specs:
        if not math.isfinite(val):
            continue
        if name == "delta_ph":
            if target == EventType.ACID.value:
                dir_score = max(0.0, -val) / thresh
            elif target == EventType.ALKALI.value:
                dir_score = max(0.0, val) / thresh
            else:
                dir_score = abs(val) / thresh
        else:
            dir_score = max(0.0, val) / thresh
        directional.append((name, float(val), dir_score))
        magnitude.append((name, float(val), abs(val) / thresh))

    if not directional:
        return []

    dir_total = sum(s for _, _, s in directional)
    if dir_total > 0.0:
        scored = directional
        total = dir_total
    else:
        mag_total = sum(s for _, _, s in magnitude)
        if mag_total > 0.0:
            scored = magnitude
            total = mag_total
        else:
            scored = [(n, v, 1.0) for n, v, _ in directional]
            total = float(len(scored))

    scored.sort(key=lambda item: item[2], reverse=True)
    return [
        {
            "feature": FEATURE_LABELS_RU.get(name, name),
            "value": val,
            "contribution": min(100.0, max(0.0, round(score / total * 100.0, 1))),
        }
        for name, val, score in scored[:top_k]
    ]


def _extract_shap_vector(
    est: Any,
    X_row: pd.DataFrame,
    classes: Sequence[str],
    class_idx: int,
    n_features: int,
) -> np.ndarray:
    if isinstance(est, CatBoostClassifier):
        pool = Pool(X_row)
        shap_raw = np.asarray(est.get_feature_importance(pool, type="ShapValues"), dtype=np.float64)
        if shap_raw.ndim == 3:
            return shap_raw[0, class_idx, :n_features]
        if shap_raw.ndim == 2:
            raw_vec = shap_raw[0, :n_features]
            return raw_vec if (len(classes) < 2 or class_idx == 1) else -raw_vec
        raise ValueError(f"Неожиданная форма ShapValues CatBoost: {shap_raw.shape}")

    if isinstance(est, LGBMClassifier):
        contrib_raw = np.asarray(est.predict_proba(X_row, pred_contrib=True), dtype=np.float64)
        if len(classes) <= 2 and contrib_raw.shape[-1] == n_features + 1:
            raw_vec = contrib_raw[0, :n_features]
            return raw_vec if (len(classes) < 2 or class_idx == 1) else -raw_vec
        contrib_mat = contrib_raw[0].reshape(len(classes), n_features + 1)
        return contrib_mat[class_idx, :n_features]

    if hasattr(est, "feature_importances_"):
        imp = np.asarray(est.feature_importances_, dtype=np.float64)
        if imp.shape == (n_features,):
            return imp
    return np.ones(n_features, dtype=np.float64)


def explain(
    features: WindowFeatures | Mapping[str, float | None],
    model: Mapping[str, Any] | RuleClassifier,
    *,
    predicted_class: str | EventType | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Возвращает топ-K признаков, объясняющих решение модели для одного окна.

    Для `CatBoostClassifier` используются `ShapValues` для целевого класса
    (или `argmax` от `predict_proba`, если `predicted_class` не задан либо отсутствует в `classes_`).
    Также поддерживаются `LGBMClassifier` (`pred_contrib=True`) и `RuleClassifier`.

    `contribution` возвращается в процентах `0..100` как нормированный вклад
    `|shap_i| / sum(|shap|) * 100` (округление до 0.1%). Приоритет отдаётся признакам
    с конечным значением (`math.isfinite`), с fallback на ненулевой SHAP при нехватке.
    """
    if top_k <= 0:
        return []

    feat_dict = extract_feature_dict(features)
    if isinstance(model, RuleClassifier):
        return _explain_rules(feat_dict, model, predicted_class=predicted_class, top_k=top_k)

    est = model["estimator"]
    if isinstance(est, RuleClassifier):
        return _explain_rules(feat_dict, est, predicted_class=predicted_class, top_k=top_k)

    feat_names = list(model.get("feature_names", FEATURE_NAMES))
    X_row = pd.DataFrame(
        [[feat_dict.get(name, float("nan")) for name in feat_names]],
        columns=feat_names,
        dtype=np.float64,
    )

    classes = [str(c) for c in est.classes_]
    raw_proba = np.asarray(est.predict_proba(X_row), dtype=np.float64)[0]
    if predicted_class is not None:
        target = predicted_class.value if isinstance(predicted_class, EventType) else str(predicted_class)
        class_idx = classes.index(target) if target in classes else int(np.argmax(raw_proba))
    else:
        class_idx = int(np.argmax(raw_proba))

    shap_vec = _extract_shap_vector(est, X_row, classes, class_idx, len(feat_names))
    clean_shap = np.where(np.isfinite(shap_vec), shap_vec, 0.0)
    abs_shap = np.abs(clean_shap)
    total_abs = float(np.sum(abs_shap))

    finite_indices = [i for i, name in enumerate(feat_names) if math.isfinite(feat_dict.get(name, float("nan")))]
    finite_indices.sort(key=lambda i: (float(abs_shap[i]), float(clean_shap[i])), reverse=True)

    selected: list[tuple[int, float]] = [
        (i, float(feat_dict[feat_names[i]])) for i in finite_indices[:top_k]
    ]
    if len(selected) < top_k:
        used = {i for i, _ in selected}
        fallback_indices = [i for i in range(len(feat_names)) if i not in used and abs_shap[i] > 0.0]
        fallback_indices.sort(key=lambda i: float(abs_shap[i]), reverse=True)
        for i in fallback_indices[: top_k - len(selected)]:
            raw_val = feat_dict.get(feat_names[i], float("nan"))
            selected.append((i, float(raw_val) if math.isfinite(raw_val) else 0.0))

    result: list[dict[str, Any]] = []
    for i, val in selected:
        name = feat_names[i]
        pct = min(100.0, max(0.0, round(float(abs_shap[i]) / total_abs * 100.0, 1))) if total_abs > 0.0 else 0.0
        result.append(
            {
                "feature": FEATURE_LABELS_RU.get(name, name),
                "value": val,
                "contribution": pct,
            }
        )
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Обучение и сравнение классификаторов river-ml")
    ap.add_argument("--sessions", type=Path, default=Path("data/sessions_synth"), help="Папка с сессиями")
    ap.add_argument("--out-model", type=Path, default=Path("exports/models/classifier.pkl"), help="Путь сохранения модели")
    ap.add_argument("--out-card", type=Path, default=Path("exports/model_card.json"), help="Путь сохранения карточки")
    ap.add_argument("--rules-config", type=Path, default=Path("configs/rules.yaml"), help="Конфиг правил")
    ap.add_argument("--n-splits", type=int, default=4, help="Число фолдов GroupKFold")
    ap.add_argument("--step-s", type=float, default=5.0, help="Шаг окна в секундах")
    ap.add_argument("--window-s", type=float, default=60.0, help="Ширина окна в секундах")
    args = ap.parse_args(argv)

    card = train_and_evaluate(
        args.sessions,
        out_model=args.out_model,
        out_card=args.out_card,
        rules_config=args.rules_config,
        n_splits=args.n_splits,
        step_s=args.step_s,
        window_s=args.window_s,
    )
    ds_info = card["dataset"]
    print(
        f"Сессий: {ds_info['n_sessions']}, окон: {ds_info['n_windows']}, "
        f"выкинуто на границах: {ds_info['n_dropped_boundary']}, прогрев: {ds_info['n_skipped_warmup']}"
    )
    for m_name in ("rules", "lgbm", "catboost"):
        m = card["metrics"][m_name]
        print(f"  {m_name:8s} | macro-F1={m['macro_f1']:.4f} | low-F1={m['low_conc_f1']:.4f} | low-acc={m['low_conc_accuracy']:.4f}")
    print(f"Лучшая модель: {card['best_model']} -> {args.out_model}, карточка -> {args.out_card}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
