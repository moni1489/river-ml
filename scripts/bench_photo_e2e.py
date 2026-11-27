"""Воспроизводимый e2e-бенчмарк задержек `video` vs `photo` на реальных записях `tea` и `turbid`."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from riverml.alarm.levels import AlarmConfig
from riverml.models.classifier import load_classifier
from riverml.models.rules import RuleClassifier
from riverml.schemas import CameraFeatures, Context, Event
from riverml.service import RiverService, load_mad_params, load_model_version, run_replay

ROOT = Path(__file__).resolve().parents[1]


def build_photo_stream(
    rows: list[dict],
    labels: list[dict],
    *,
    scheduled_steps_s: tuple[float, ...] = (0.0, 60.0, 120.0, 180.0, 240.0),
    burst_offsets_s: tuple[float, ...] = (0.0, 2.0, 4.0),
    burst_concs: tuple[str, ...] = ("conc1", "conc2"),
) -> list[dict]:
    """Строит поток `photo`-режима (плановые снимки + 3-кадровые серии на начале доз)."""
    t0 = float(rows[0]["recv_ts"])
    selected: dict[int, dict] = {}

    def nearest_idx(target_ts: float) -> int:
        return min(range(len(rows)), key=lambda i: abs(float(rows[i]["recv_ts"]) - target_ts))

    for dt in scheduled_steps_s:
        idx = nearest_idx(t0 + dt)
        rec = dict(rows[idx])
        rec["capture"] = "photo_scheduled"
        selected[idx] = rec

    for lb in labels:
        if lb.get("conc") in burst_concs:
            dose_ts = float(lb["t0"])
            for off in burst_offsets_s:
                idx = nearest_idx(dose_ts + off)
                rec = dict(rows[idx])
                rec["capture"] = "photo_burst"
                selected[idx] = rec

    return [selected[i] for i in sorted(selected)]


class _SignalTrackerService(RiverService):
    """Фиксирует момент первого появления `camera_color` / `camera_turbid` на тиках."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.first_signal_ts: dict[str, float] = {}

    def tick(self, now: float, context: Context | None = None) -> list[Event]:
        events = super().tick(now, context=context)
        for pipe in self.nodes.values():
            for sig in ("camera_color", "camera_turbid", "camera_foam"):
                if pipe._cam_active.get(sig) and sig not in self.first_signal_ts:
                    self.first_signal_ts[sig] = float(now)
        return events


def evaluate_session(
    name: str,
    mode: str,
    rows: list[dict],
    labels: list[dict],
    *,
    classifier_mode: str = "model",
) -> dict[str, object]:
    t0 = float(rows[0]["recv_ts"])
    expected_sig = "camera_color" if name == "tea" else "camera_turbid"
    dose_conc = "conc1" if name == "tea" else "conc2"
    dose_ts = next(float(lb["t0"]) for lb in labels if lb.get("conc") == dose_conc)

    with tempfile.TemporaryDirectory() as td:
        sdir = Path(td)
        (sdir / "camera.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8",
        )
        mad = load_mad_params(ROOT / "configs" / "detector.yaml")
        alarm = AlarmConfig.from_yaml(ROOT / "configs" / "alarm.yaml")
        clf = RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml")
        ml = load_classifier(ROOT / "exports" / "models" / "classifier.pkl") if classifier_mode == "model" else None
        mv = load_model_version(ROOT / "exports" / "model_card.json", ml) if ml is not None else clf.model_version

        svc = _SignalTrackerService(
            mad,
            alarm,
            clf,
            out_path=sdir / "events.jsonl",
            cam_stale_s=1200.0 if mode == "photo" else None,
            photo_cam_stale_s=1200.0,
            ml_model=ml,
            model_version=mv,
            camera_only=True,
        )
        events = run_replay(sdir, svc, speed=0.0)

    sig_ts = svc.first_signal_ts.get(expected_sig)
    first_ev = next((ev for ev in events if ev.level.value != "green"), None)

    return {
        "session": name,
        "mode": mode,
        "frames": len(rows),
        "dose_conc": dose_conc,
        "dose_dt_s": round(dose_ts - t0, 2),
        "signal": expected_sig,
        "signal_dt_s": round(sig_ts - t0, 2) if sig_ts is not None else None,
        "signal_delay_s": round(sig_ts - dose_ts, 2) if sig_ts is not None else None,
        "event_dt_s": round(first_ev.ts - t0, 2) if first_ev is not None else None,
        "event_delay_s": round(first_ev.ts - dose_ts, 2) if first_ev is not None else None,
        "event_level": first_ev.level.value if first_ev is not None else None,
        "event_type": first_ev.event_type.value if first_ev is not None else None,
        "event_signals": list(first_ev.signals) if first_ev is not None else [],
    }


def main() -> int:
    results: list[dict[str, object]] = []
    for name in ("tea", "turbid"):
        rows = [
            json.loads(line)
            for line in (ROOT / "data" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        labels = [
            json.loads(line)
            for line in (ROOT / "data" / "sessions_real" / name / "labels.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        photo_rows = build_photo_stream(rows, labels)
        results.append(evaluate_session(name, "video", rows, labels))
        results.append(evaluate_session(name, "photo", photo_rows, labels))

    header = (
        f"{'session':7s} | {'mode':5s} | {'frames':6s} | {'dose(s)':8s} | "
        f"{'sig(s)':8s} | {'sig_lat':7s} | {'ev(s)':8s} | {'ev_lat':7s} | {'type':6s} | signals"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{str(r['session']):7s} | {str(r['mode']):5s} | {str(r['frames']):>6s} | "
            f"{str(r['dose_dt_s']):>8s} | {str(r['signal_dt_s']):>8s} | {str(r['signal_delay_s']):>7s} | "
            f"{str(r['event_dt_s']):>8s} | {str(r['event_delay_s']):>7s} | {str(r['event_type']):6s} | "
            f"{r['event_signals']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
