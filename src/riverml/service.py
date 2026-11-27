"""Онлайн-сервис обработки телеметрии и фич камеры (MQTT + replay)."""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from riverml.alarm.levels import AlarmConfig, AlarmMachine
from riverml.context import ContextConfig, WeatherClient, daylight_from_light_raw
from riverml.detect.mad import MadDetector, MadParams
from riverml.features.window import PHOTO_CAPTURE_MODES, FeatureWindow, WindowFeatures, compute_ec25
from riverml.models.baseline import LGBMDiurnalBaseline, SeasonalBaseline
from riverml.models.classifier import explain, load_classifier, predict_proba
from riverml.models.rules import RuleClassifier
from riverml.schemas import CameraFeatures, Context, EdgeState, Event, EventType, Evidence, ExplanationItem, Level, Telemetry
from riverml.vision.capture import VisionConfig, load_vision_config

DEFAULT_BASELINE_MODELS: dict[str, Path] = {
    "lgbm": Path("exports/models/baseline_lgbm.pkl"),
    "seasonal": Path("exports/models/baseline_seasonal.pkl"),
}
DEFAULT_CLASSIFIER_MODEL = Path("exports/models/classifier.pkl")
DEFAULT_MODEL_CARD = Path("exports/model_card.json")


def load_model_version(
    card_path: Path | str | None,
    model_artifact: Mapping[str, Any] | None = None,
) -> str:
    """Извлекает `model_version` из `model_card.json` или метаданных модели."""
    if card_path is not None:
        p = Path(card_path)
        if p.exists():
            card = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(card, Mapping):
                if card.get("model_version"):
                    return str(card["model_version"])
                if card.get("best_model"):
                    return f"{card['best_model']}-1"
    if isinstance(model_artifact, Mapping):
        if model_artifact.get("model_version"):
            return str(model_artifact["model_version"])
        if model_artifact.get("model_name"):
            return f"{model_artifact['model_name']}-1"
    return "model-1"


def load_mad_params(path: Path | str) -> MadParams:
    """Читает параметры MadParams из YAML-конфига."""
    c = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return MadParams(
        window=int(c["window"]),
        k=float(c["k"]),
        consec=int(c["consec"]),
        min_channels=int(c["min_channels"]),
        max_freeze=int(c["max_freeze"]),
        eps={str(k): float(v) for k, v in c["eps"].items()},
    )


def load_baseline_model(mode: str, model_path: Path | str | None = None) -> Any | None:
    """Загружает сохранённую суточную модель (`lgbm` или `seasonal`) либо возвращает `None`."""
    norm = (mode or "none").strip().lower()
    if norm == "none":
        return None
    if norm not in DEFAULT_BASELINE_MODELS:
        raise ValueError(f"неизвестный режим baseline: {mode!r}")
    path = Path(model_path) if model_path is not None else DEFAULT_BASELINE_MODELS[norm]
    if not path.exists():
        raise FileNotFoundError(f"не найден файл модели baseline: {path}")
    return joblib.load(path)


class NodePipeline:
    """Состояние конвейера для одного поста мониторинга."""

    _SLOT_SECONDS: float = 900.0
    _MAX_SLOTS: int = 1500

    def __init__(
        self,
        node: str,
        mad_params: MadParams,
        alarm_cfg: AlarmConfig,
        classifier: RuleClassifier,
        *,
        heartbeat_s: float = 30.0,
        stale_s: float = 30.0,
        cam_stale_s: float | None = None,
        photo_cam_stale_s: float = 1200.0,
        context_cfg: ContextConfig | None = None,
        baseline_model: Any | None = None,
        baseline_mode: str = "none",
        ml_model: Mapping[str, Any] | None = None,
        model_version: str | None = None,
        camera_only: bool = False,
    ) -> None:
        self.node = node
        self.camera_only = bool(camera_only)
        if self.camera_only:
            cam_eps = dict(mad_params.eps)
            cam_eps.setdefault("dE", 1.0)
            cam_eps.setdefault("turb", mad_params.eps.get("turb", 0.01))
            det_params = MadParams(
                window=mad_params.window,
                k=mad_params.k,
                consec=mad_params.consec,
                min_channels=mad_params.min_channels,
                max_freeze=mad_params.max_freeze,
                eps=cam_eps,
            )
            self.channels: tuple[str, ...] = ("dE", "turb")
        else:
            det_params = mad_params
            self.channels = tuple(mad_params.eps.keys())
        self.detector = MadDetector(det_params, self.channels)
        self.alarm = AlarmMachine(alarm_cfg)
        self.stale_s = float(stale_s)
        self.cam_stale_s = float(stale_s if cam_stale_s is None else cam_stale_s)
        self.photo_cam_stale_s = float(photo_cam_stale_s)
        self.window = FeatureWindow(
            buffer_s=max(300.0, self.cam_stale_s),
            feature_s=60.0,
            baseline_s=120.0,
            photo_window_n=5,
            photo_baseline_n=6,
        )
        self.classifier = classifier
        self.ml_model = ml_model
        self._model_version = model_version or (
            load_model_version(None, ml_model) if ml_model is not None else classifier.model_version
        )
        self.heartbeat_s = float(heartbeat_s)
        self.context_cfg = context_cfg or ContextConfig()
        self.baseline_mode = (baseline_mode or "none").lower()
        self.baseline_model = baseline_model if self.baseline_mode != "none" else None

        self._last_tel: tuple[float, Telemetry] | None = None
        self._last_cam: tuple[float, CameraFeatures] | None = None
        self._event_id: str | None = None
        self._last_emit_ts: float | None = None
        self._daylight_state: bool | None = None
        self._slot_history: dict[int, dict[str, list[float]]] = {}
        self._channel_baseline_active: dict[str, bool] = {}
        self._cam_consec: dict[str, int] = {
            "camera_color": 0,
            "camera_turbid": 0,
            "camera_foam": 0,
        }
        self._cam_active: dict[str, bool] = {
            "camera_color": False,
            "camera_turbid": False,
            "camera_foam": False,
        }
        self._pending_cams: deque[tuple[float, CameraFeatures]] = deque()
        self._burst_hist: deque[tuple[float, CameraFeatures]] = deque()

    def ingest_telemetry(self, msg: Telemetry) -> float:
        if self.camera_only:
            return float(msg.recv_ts if msg.recv_ts is not None else msg.ts)
        ts = self.window.push_telemetry(msg)
        if self._last_tel is None or ts >= self._last_tel[0]:
            self._last_tel = (ts, msg)
        if self.baseline_model is not None:
            slot_id = int(math.floor(ts / self._SLOT_SECONDS))
            bucket = self._slot_history.setdefault(slot_id, {"ph": [], "t_water": []})
            if msg.ph is not None and math.isfinite(msg.ph):
                bucket["ph"].append(float(msg.ph))
            if msg.t_water_c is not None and math.isfinite(msg.t_water_c):
                bucket["t_water"].append(float(msg.t_water_c))
            if len(self._slot_history) > self._MAX_SLOTS:
                cutoff = slot_id - self._MAX_SLOTS
                for old_key in [k for k in self._slot_history if k < cutoff]:
                    del self._slot_history[old_key]
        return ts

    def ingest_camera(self, msg: CameraFeatures) -> float:
        ts = self.window.push_camera(msg)
        if self._last_cam is None or ts >= self._last_cam[0]:
            self._last_cam = (ts, msg)
        if msg.capture in PHOTO_CAPTURE_MODES:
            self._pending_cams.append((ts, msg))
        else:
            self._pending_cams.clear()
            self._burst_hist.clear()
        return ts

    def _build_baseline_frame(
        self,
        now: float,
        raw_ph: float | None,
        raw_tw: float | None,
    ) -> pd.DataFrame | None:
        model = self.baseline_model
        if model is None:
            return None
        cur_slot = int(math.floor(now / self._SLOT_SECONDS))
        past_keys = [k for k in self._slot_history if k < cur_slot]
        if not past_keys:
            return None

        if isinstance(model, LGBMDiurnalBaseline) or hasattr(model, "lags"):
            lags = tuple(getattr(model, "lags", (1, 2, 3, 4, 96)))
            win_24h = int(getattr(model, "win_24h", 96))
            req_past = max(max(lags), win_24h)
            if len(past_keys) < req_past:
                return None
            start_slot = cur_slot - req_past
        else:
            lookback_days = int(getattr(model, "lookback_days", 14))
            level_steps = int(getattr(model, "level_steps", 96))
            max_hist = lookback_days * 96 + level_steps
            start_slot = max(min(past_keys), cur_slot - max_hist)

        ts_list: list[pd.Timestamp] = []
        ph_list: list[float] = []
        tw_list: list[float] = []
        for s_id in range(start_slot, cur_slot):
            ts_list.append(pd.Timestamp(s_id * self._SLOT_SECONDS, unit="s", tz="UTC"))
            bucket = self._slot_history.get(s_id)
            ph_vals = bucket["ph"] if bucket else []
            tw_vals = bucket["t_water"] if bucket else []
            ph_list.append(float(np.median(ph_vals)) if ph_vals else float("nan"))
            tw_list.append(float(np.median(tw_vals)) if tw_vals else float("nan"))

        ts_list.append(pd.Timestamp(now, unit="s", tz="UTC"))
        ph_list.append(float(raw_ph) if (raw_ph is not None and math.isfinite(raw_ph)) else float("nan"))
        tw_list.append(float(raw_tw) if (raw_tw is not None and math.isfinite(raw_tw)) else float("nan"))

        return pd.DataFrame({"ph": ph_list, "t_water": tw_list}, index=pd.DatetimeIndex(ts_list))

    def _predict_expected(
        self,
        now: float,
        raw_ph: float | None,
        raw_tw: float | None,
    ) -> dict[str, float]:
        model = self.baseline_model
        if model is None or (raw_ph is None and raw_tw is None):
            return {}
        df = self._build_baseline_frame(now, raw_ph, raw_tw)
        if df is None:
            return {}

        expected: dict[str, float] = {}
        targets = {"ph": raw_ph, "t_water": raw_tw}

        if hasattr(model, "_features") and hasattr(model, "feature_names_") and hasattr(model, "models_"):
            for ch, raw_val in targets.items():
                if raw_val is None or not math.isfinite(raw_val):
                    continue
                if ch not in model.models_ or ch not in model.feature_names_:
                    continue
                try:
                    feat_cols = model.feature_names_[ch]
                    feats = model._features(df, ch)[feat_cols]
                    last_row = feats.iloc[[-1]]
                    if last_row.isna().any().any() or not np.isfinite(last_row.to_numpy(dtype=float)).all():
                        continue
                    pred_val = float(model.models_[ch].predict(last_row)[0])
                    if math.isfinite(pred_val):
                        expected[ch] = pred_val
                except Exception:
                    continue
            return expected

        try:
            pred_df = model.predict(df)
        except Exception:
            return {}
        for ch, raw_val in targets.items():
            if raw_val is None or not math.isfinite(raw_val) or ch not in pred_df.columns:
                continue
            val = float(pred_df[ch].iloc[-1])
            if math.isfinite(val):
                expected[ch] = val
        return expected

    def _detector_sample(self, now: float) -> tuple[dict[str, float | None], CameraFeatures | None, Telemetry | None]:
        sample: dict[str, float | None] = {}
        fresh_tel: Telemetry | None = None
        if not self.camera_only and self._last_tel is not None and (now - self._last_tel[0]) <= self.stale_s:
            fresh_tel = self._last_tel[1]
            raw_ph = fresh_tel.ph
            raw_tw = fresh_tel.t_water_c
            expected = self._predict_expected(now, raw_ph, raw_tw)

            for ch, raw_val in (("ph", raw_ph), ("t_water", raw_tw)):
                if raw_val is None or not math.isfinite(raw_val):
                    continue
                using_base = ch in expected
                prev_mode = self._channel_baseline_active.get(ch)
                if prev_mode is not None and prev_mode != using_base:
                    self.detector = MadDetector(self.detector.p, self.channels)
                    self._channel_baseline_active.clear()
                    break
            for ch, raw_val in (("ph", raw_ph), ("t_water", raw_tw)):
                if raw_val is not None and math.isfinite(raw_val):
                    self._channel_baseline_active[ch] = ch in expected

            sample["ph"] = (raw_ph - expected["ph"]) if (raw_ph is not None and "ph" in expected) else raw_ph
            sample["ec"] = compute_ec25(fresh_tel.ec_us_cm, fresh_tel.ec25_us_cm, fresh_tel.t_water_c)
            sample["t_water"] = (raw_tw - expected["t_water"]) if (raw_tw is not None and "t_water" in expected) else raw_tw

        fresh_cam: CameraFeatures | None = None
        if self._last_cam is not None:
            cam_timeout = self.cam_stale_s
            if self._last_cam[1].capture in ("photo_scheduled", "photo_burst"):
                cam_timeout = max(cam_timeout, self.photo_cam_stale_s)
            if (now - self._last_cam[0]) <= cam_timeout:
                fresh_cam = self._last_cam[1]
                if self.camera_only:
                    sample["dE"] = fresh_cam.dE
                sample["turb"] = fresh_cam.turbidity

        return sample, fresh_cam, fresh_tel

    def _classify(self, wf: WindowFeatures, level: Level) -> tuple[EventType, dict[EventType, float], str]:
        if self.ml_model is None:
            event_type, proba = self.classifier.classify(wf, level=level)
            return event_type, proba, self.classifier.model_version

        proba = predict_proba(wf, self.ml_model)
        if level is Level.GREEN:
            return EventType.NORMAL, proba, self._model_version

        best_type, best_p = max(proba.items(), key=lambda kv: kv[1])
        if best_p < 0.5:
            return EventType.UNKNOWN, proba, self._model_version
        return best_type, proba, self._model_version

    def _drain_pending_photos(self, now: float) -> list[tuple[float, CameraFeatures]]:
        ready: list[tuple[float, CameraFeatures]] = []
        kept: deque[tuple[float, CameraFeatures]] = deque()
        for ts, cam in self._pending_cams:
            if ts <= now + 1e-9:
                ready.append((ts, cam))
            else:
                kept.append((ts, cam))
        self._pending_cams = kept
        ready.sort(key=lambda item: item[0])
        return ready

    def _update_camera_signals(
        self,
        now: float,
        fresh_cam: CameraFeatures | None,
        signals: list[str],
        severity: float,
    ) -> float:
        new_photos = self._drain_pending_photos(now)
        if fresh_cam is None:
            for sig_name in self._cam_consec:
                self._cam_consec[sig_name] = 0
                self._cam_active[sig_name] = False
            self._burst_hist.clear()
            return severity

        rcfg = self.classifier.cfg
        turb_thresh = getattr(rcfg, "turbid_delta_min", rcfg.turbid_delta_turbidity_min)
        cam_specs = (
            ("camera_color", "dE", rcfg.color_de_min, getattr(rcfg, "color_consec", 3)),
            ("camera_turbid", "turbidity", turb_thresh, getattr(rcfg, "turbid_consec", 3)),
            ("camera_foam", "foam_frac", rcfg.foam_frac_min, getattr(rcfg, "foam_consec", 3)),
        )

        is_photo = fresh_cam.capture in PHOTO_CAPTURE_MODES or bool(new_photos)
        if not is_photo:
            for sig_name, attr, thresh, req_consec in cam_specs:
                val = float(getattr(fresh_cam, attr))
                if math.isfinite(val) and val > thresh:
                    self._cam_consec[sig_name] += 1
                    if self._cam_consec[sig_name] >= req_consec:
                        self._cam_active[sig_name] = True
                        if sig_name not in signals:
                            signals.append(sig_name)
                        severity = max(severity, val / thresh)
                else:
                    self._cam_consec[sig_name] = 0
                    self._cam_active[sig_name] = False
            return severity

        for ts, cam in new_photos:
            if cam.capture == "photo_burst":
                while self._burst_hist and self._burst_hist[0][0] < ts - 15.0:
                    self._burst_hist.popleft()
                self._burst_hist.append((ts, cam))
                for sig_name, attr, thresh, req_consec in cam_specs:
                    val = float(getattr(cam, attr))
                    if math.isfinite(val) and val > thresh:
                        self._cam_consec[sig_name] += 1
                        hits = sum(
                            1
                            for _, f in self._burst_hist
                            if math.isfinite(float(getattr(f, attr))) and float(getattr(f, attr)) > thresh
                        )
                        if hits >= 2 or req_consec <= 1:
                            self._cam_consec[sig_name] = max(self._cam_consec[sig_name], req_consec)
                        self._cam_active[sig_name] = self._cam_consec[sig_name] >= req_consec
                    else:
                        self._cam_consec[sig_name] = 0
                        self._cam_active[sig_name] = False
            else:
                self._burst_hist.clear()
                for sig_name, attr, thresh, req_consec in cam_specs:
                    val = float(getattr(cam, attr))
                    if math.isfinite(val) and val > thresh:
                        self._cam_consec[sig_name] += 1
                        self._cam_active[sig_name] = self._cam_consec[sig_name] >= min(req_consec, 2)
                    else:
                        self._cam_consec[sig_name] = 0
                        self._cam_active[sig_name] = False

        for sig_name, attr, thresh, _ in cam_specs:
            if self._cam_active[sig_name]:
                if sig_name not in signals:
                    signals.append(sig_name)
                val = float(getattr(fresh_cam, attr))
                severity = max(severity, val / thresh if (math.isfinite(val) and val > thresh) else 1.0)
        return severity

    def step(self, now: float, context: Context | None = None) -> Event | None:
        """Выполняет один тик конвейера на время `now` и возвращает Event при необходимости."""
        now = float(now)
        sample, fresh_cam, fresh_tel = self._detector_sample(now)
        det_step = self.detector.update(sample)

        if self.camera_only:
            signals: list[str] = []
        else:
            signals = list(det_step.flags)
        severity = float(det_step.severity)

        severity = self._update_camera_signals(now, fresh_cam, signals, severity)

        win_state = det_step.state
        if win_state is EdgeState.NORMAL and (
            any(s.startswith("camera_") for s in signals) or any(c > 0 for c in self._cam_consec.values())
        ):
            win_state = EdgeState.SUSPECT
        wf = self.window.compute(now, state=win_state)

        ctx = context or Context()
        daylight = ctx.daylight
        if fresh_tel is not None and fresh_tel.light_raw is not None:
            self._daylight_state = daylight_from_light_raw(
                fresh_tel.light_raw,
                self._daylight_state,
                self.context_cfg.day_on_threshold,
                self.context_cfg.day_off_threshold,
            )
            daylight = self._daylight_state

        level_out = self.alarm.update(
            now,
            len(signals),
            severity,
            rain_mm_24h=ctx.rain_mm_24h,
            snowmelt=ctx.snowmelt,
        )

        is_active = level_out.level is not Level.GREEN
        heartbeat_due = is_active and (
            self._last_emit_ts is None or (now - self._last_emit_ts) >= (self.heartbeat_s - 1e-9)
        )
        if not level_out.changed and not heartbeat_due:
            return None

        if self._event_id is None:
            self._event_id = uuid.uuid4().hex

        event_type, proba, model_ver = self._classify(wf, level_out.level)
        explanation: list[ExplanationItem] | None = None
        if self.ml_model is not None and not isinstance(self.ml_model.get("estimator"), RuleClassifier):
            raw_expl = explain(wf, self.ml_model, predicted_class=event_type, top_k=3)
            explanation = [ExplanationItem.model_validate(item) for item in raw_expl]

        ev = Event(
            event_id=self._event_id,
            node=self.node,
            ts=now,
            level=level_out.level,
            event_type=event_type,
            proba=proba,
            signals=signals,
            baseline=wf.to_baseline_schema(),
            delta=wf.to_delta_schema(),
            duration_s=level_out.duration_s,
            context=Context(
                rain_mm_24h=ctx.rain_mm_24h,
                snowmelt=ctx.snowmelt,
                daylight=daylight,
                downgraded=level_out.downgraded,
            ),
            evidence=Evidence(telemetry_seq=wf.telemetry_seq, frame=wf.latest_frame),
            explanation=explanation,
            model_version=model_ver,
        )

        if level_out.level is Level.GREEN:
            self._event_id = None
            self._last_emit_ts = None
        else:
            self._last_emit_ts = now
        return ev


class RiverService:
    """Координатор узлов, сериализации Event в JSONL и публикации в MQTT."""

    def __init__(
        self,
        mad_params: MadParams,
        alarm_cfg: AlarmConfig,
        classifier: RuleClassifier,
        *,
        out_path: Path | str = Path("data/events.jsonl"),
        node_filter: str | None = None,
        publisher: Callable[[Event], None] | None = None,
        heartbeat_s: float = 30.0,
        cam_stale_s: float | None = None,
        photo_cam_stale_s: float = 1200.0,
        context_cfg: ContextConfig | None = None,
        weather_client: WeatherClient | None = None,
        baseline_model: Any | None = None,
        baseline_mode: str = "none",
        weather_retry_s: float = 60.0,
        ml_model: Mapping[str, Any] | None = None,
        model_version: str | None = None,
        camera_only: bool = False,
    ) -> None:
        self.mad_params = mad_params
        self.alarm_cfg = alarm_cfg
        self.classifier = classifier
        self.out_path = Path(out_path)
        self.node_filter = node_filter
        self.publisher = publisher
        self.heartbeat_s = float(heartbeat_s)
        self.cam_stale_s = cam_stale_s
        self.photo_cam_stale_s = float(photo_cam_stale_s)
        self.context_cfg = context_cfg or ContextConfig()
        self.weather_client = weather_client if weather_client is not None else WeatherClient(self.context_cfg)
        self.baseline_model = baseline_model
        self.baseline_mode = baseline_mode
        self.weather_retry_s = float(weather_retry_s)
        self.ml_model = ml_model
        self.model_version = model_version
        self.camera_only = bool(camera_only)
        self._last_empty_weather_ts: float | None = None
        self.nodes: dict[str, NodePipeline] = {}
        self._lock = threading.Lock()

    def _get_node(self, node: str) -> NodePipeline:
        pipe = self.nodes.get(node)
        if pipe is None:
            pipe = NodePipeline(
                node,
                self.mad_params,
                self.alarm_cfg,
                self.classifier,
                heartbeat_s=self.heartbeat_s,
                cam_stale_s=self.cam_stale_s,
                photo_cam_stale_s=self.photo_cam_stale_s,
                context_cfg=self.context_cfg,
                baseline_model=self.baseline_model,
                baseline_mode=self.baseline_mode,
                ml_model=self.ml_model,
                model_version=self.model_version,
                camera_only=self.camera_only,
            )
            self.nodes[node] = pipe
        return pipe

    def ingest_telemetry(self, msg: Telemetry) -> None:
        if self.camera_only:
            return
        if self.node_filter is not None and msg.node != self.node_filter:
            return
        with self._lock:
            self._get_node(msg.node).ingest_telemetry(msg)

    def ingest_camera(self, msg: CameraFeatures) -> None:
        if self.node_filter is not None and msg.node != self.node_filter:
            return
        with self._lock:
            self._get_node(msg.node).ingest_camera(msg)

    def _emit(self, ev: Event) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        line = ev.model_dump_json(by_alias=True)
        with self.out_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.publisher is not None:
            self.publisher(ev)

    def _resolve_context(self, now: float, context: Context | None) -> Context:
        if context is not None:
            return context
        if self.weather_client is None:
            return Context()
        if (
            self._last_empty_weather_ts is not None
            and abs(now - self._last_empty_weather_ts) < self.weather_retry_s
        ):
            return Context()
        w = self.weather_client.get_context(now)
        if w.rain_mm_24h is None and not w.snowmelt and w.sunrise is None and w.sunset is None:
            self._last_empty_weather_ts = now
        else:
            self._last_empty_weather_ts = None
        return Context(
            rain_mm_24h=w.rain_mm_24h,
            snowmelt=w.snowmelt,
            daylight=w.daylight(now),
        )

    def tick(self, now: float, context: Context | None = None) -> list[Event]:
        resolved_ctx = self._resolve_context(now, context)
        emitted: list[Event] = []
        with self._lock:
            for pipe in self.nodes.values():
                ev = pipe.step(now, context=resolved_ctx)
                if ev is not None:
                    emitted.append(ev)
        for ev in emitted:
            self._emit(ev)
        return emitted


def _load_replay_stream(
    replay_dir: Path,
    node_filter: str | None = None,
    *,
    camera_only: bool = False,
) -> list[tuple[float, int, str, Telemetry | CameraFeatures]]:
    tel_path = replay_dir / "telemetry.jsonl"
    cam_path = replay_dir / "camera.jsonl"
    if camera_only:
        if not cam_path.exists():
            raise FileNotFoundError(f"Не найден файл камеры: {cam_path}")
    elif not tel_path.exists():
        raise FileNotFoundError(f"Не найден файл телеметрии: {tel_path}")

    items: list[tuple[float, int, str, Telemetry | CameraFeatures]] = []

    def _read_jsonl(path: Path, kind: str, order: int) -> None:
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
            if node_filter is not None and msg.node != node_filter:
                continue
            items.append((ts, order, kind, msg))

    if not camera_only:
        _read_jsonl(tel_path, "telemetry", 0)
    _read_jsonl(cam_path, "camera", 1)
    items.sort(key=lambda item: (item[0], item[1]))
    return items


def run_replay(
    replay_dir: Path | str,
    service: RiverService,
    *,
    speed: float = 1.0,
    tick_s: float = 5.0,
    node: str | None = None,
) -> list[Event]:
    """Проигрывает сохранённую сессию по `recv_ts` с шагом тика `tick_s`."""
    stream = _load_replay_stream(
        Path(replay_dir),
        node_filter=node or service.node_filter,
        camera_only=service.camera_only,
    )
    if not stream:
        return []

    emitted: list[Event] = []
    t_cur = stream[0][0]
    t_end = stream[-1][0]
    idx = 0
    n = len(stream)

    while t_cur <= t_end + 1e-9:
        while idx < n and stream[idx][0] <= t_cur + 1e-9:
            _, _, kind, msg = stream[idx]
            if kind == "telemetry":
                service.ingest_telemetry(msg)  # type: ignore[arg-type]
            else:
                service.ingest_camera(msg)  # type: ignore[arg-type]
            idx += 1

        emitted.extend(service.tick(t_cur))
        t_next = t_cur + tick_s
        if speed > 0 and t_next <= t_end + 1e-9:
            time.sleep(tick_s / speed)
        t_cur = t_next

    return emitted


def run_mqtt(
    host: str,
    port: int,
    service: RiverService,
    *,
    tick_s: float = 5.0,
    prefix: str = "water",
    node: str | None = None,
) -> None:
    """Подписка на MQTT water/+/telemetry и water/+/camera с тиками каждые `tick_s` секунд."""
    import paho.mqtt.client as mqtt

    connected = threading.Event()
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    def publish_event(ev: Event) -> None:
        if connected.is_set():
            client.publish(f"{prefix}/{ev.node}/event", ev.model_dump_json(by_alias=True))

    service.publisher = publish_event

    def on_connect(c, _ud, _flags, rc, _props=None):
        if rc != 0:
            print(f"MQTT connect rc={rc}", file=sys.stderr)
            return
        connected.set()
        node_pat = node or "+"
        if service.camera_only:
            c.subscribe(f"{prefix}/{node_pat}/camera")
            print(f"MQTT подключён {host}:{port}, подписка {prefix}/{node_pat}/camera (camera-only)", file=sys.stderr)
        else:
            c.subscribe(f"{prefix}/{node_pat}/telemetry")
            c.subscribe(f"{prefix}/{node_pat}/camera")
            print(f"MQTT подключён {host}:{port}, подписка {prefix}/{node_pat}/{{telemetry,camera}}", file=sys.stderr)

    def on_disconnect(_c, _ud, _flags, rc, _props=None):
        connected.clear()
        if rc != 0:
            print(f"MQTT отключение rc={rc}, переподключение...", file=sys.stderr)

    def on_message(_c, _ud, msg):
        kind = msg.topic.rsplit("/", 1)[-1]
        if kind not in ("telemetry", "camera"):
            return
        try:
            obj = json.loads(msg.payload)
        except json.JSONDecodeError:
            print(f"битый JSON в {msg.topic}", file=sys.stderr)
            return
        if isinstance(obj, dict):
            obj.pop("topic", None)
        try:
            if kind == "telemetry":
                service.ingest_telemetry(Telemetry.model_validate(obj))
            else:
                service.ingest_camera(CameraFeatures.model_validate(obj))
        except Exception as exc:
            print(f"ошибка валидации {msg.topic}: {exc}", file=sys.stderr)

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    client.reconnect_delay_set(1, 10)
    client.connect_async(host, port)
    client.loop_start()

    stop = threading.Event()

    def _sig(*_):
        stop.set()

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    try:
        while not stop.wait(tick_s):
            service.tick(time.time())
    finally:
        client.loop_stop()
        client.disconnect()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="riverml.service", description="Онлайн-конвейер river-ml")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--host", help="MQTT-брокер (подписка на water/+/telemetry и water/+/camera)")
    src.add_argument("--replay", type=Path, help="Папка сессии с telemetry.jsonl [и camera.jsonl]")

    ap.add_argument("--port", type=int, default=1883, help="Порт MQTT-брокера (по умолчанию 1883)")
    ap.add_argument("--speed", type=float, default=1.0, help="Ускорение replay (0 — без пауз)")
    ap.add_argument("--out", type=Path, default=Path("data/events.jsonl"), help="Путь вывода Event JSONL")
    ap.add_argument("--rules", type=Path, default=Path("configs/rules.yaml"), help="Конфиг правил")
    ap.add_argument(
        "--classifier",
        choices=("rules", "model"),
        default="model" if DEFAULT_CLASSIFIER_MODEL.exists() else "rules",
        help="Классификатор событий: rules или model (по умолчанию model при наличии classifier.pkl)",
    )
    ap.add_argument(
        "--classifier-model",
        type=Path,
        default=DEFAULT_CLASSIFIER_MODEL,
        help="Путь к .pkl ML-классификатора (по умолчанию exports/models/classifier.pkl)",
    )
    ap.add_argument(
        "--model-card",
        type=Path,
        default=DEFAULT_MODEL_CARD,
        help="Путь к карточке модели JSON (по умолчанию exports/model_card.json)",
    )
    ap.add_argument("--detector-config", type=Path, default=Path("configs/detector.yaml"), help="Конфиг MAD")
    ap.add_argument("--alarm-config", type=Path, default=Path("configs/alarm.yaml"), help="Конфиг AlarmMachine")
    ap.add_argument(
        "--context-config",
        type=Path,
        default=Path("configs/context.yaml"),
        help="Конфиг погодного контекста и освещённости",
    )
    ap.add_argument(
        "--vision-config",
        type=Path,
        default=Path("configs/vision.yaml"),
        help="Конфиг камеры (в photo-режиме таймаут камеры = 2 * photo_interval_s)",
    )
    ap.add_argument(
        "--baseline",
        choices=("none", "seasonal", "lgbm"),
        default="none",
        help="Суточная модель снятия тренда для ph/t_water (по умолчанию none)",
    )
    ap.add_argument(
        "--baseline-model",
        type=Path,
        default=None,
        help="Путь к .pkl суточной модели (по умолчанию exports/models/baseline_lgbm.pkl)",
    )
    ap.add_argument("--camera-only", action="store_true", help="Режим только по камере (без телеметрии)")
    ap.add_argument("--node", default=None, help="Фильтр по имени поста (node)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    mad_params = load_mad_params(args.detector_config)
    alarm_cfg = AlarmConfig.from_yaml(args.alarm_config)
    classifier = RuleClassifier.from_yaml(args.rules)
    if args.classifier == "model":
        ml_model = load_classifier(args.classifier_model)
        model_version = load_model_version(args.model_card, ml_model)
    else:
        ml_model = None
        model_version = classifier.model_version
    if args.context_config.exists() or args.context_config != Path("configs/context.yaml"):
        context_cfg = ContextConfig.from_yaml(args.context_config)
    else:
        context_cfg = ContextConfig()
    baseline_model = load_baseline_model(args.baseline, args.baseline_model)

    if args.vision_config.exists() or args.vision_config != Path("configs/vision.yaml"):
        vision_cfg = load_vision_config(args.vision_config)
    else:
        vision_cfg = VisionConfig()
    photo_cam_stale_s = 2.0 * vision_cfg.photo_interval_s
    cam_stale_s = photo_cam_stale_s if vision_cfg.mode == "photo" else None

    service = RiverService(
        mad_params,
        alarm_cfg,
        classifier,
        out_path=args.out,
        node_filter=args.node,
        cam_stale_s=cam_stale_s,
        photo_cam_stale_s=photo_cam_stale_s,
        context_cfg=context_cfg,
        baseline_model=baseline_model,
        baseline_mode=args.baseline,
        ml_model=ml_model,
        model_version=model_version,
        camera_only=args.camera_only,
    )
    if args.replay is not None:
        run_replay(args.replay, service, speed=args.speed, node=args.node)
    else:
        run_mqtt(args.host, args.port, service, node=args.node)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
