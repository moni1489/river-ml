"""Повтор реального размеченного инцидента GECCO в MQTT-поток `water/<node>/telemetry`."""
from __future__ import annotations

import argparse
import re
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from riverml.datasets.load import CHANNELS, GECCO_MAP, load_dataset, load_gecco
from riverml.detect.evaluate import segments
from riverml.detect.mad import MadDetector, MadParams
from riverml.schemas import EdgeState, Telemetry
from riverml.service import load_mad_params

DEFAULT_DETECTOR_CONFIG = Path("configs/detector.yaml")
DEFAULT_EXTERNAL_DIR = Path("data/external")
TARGET_EC_BASE_US_CM = 400.0
DEFAULT_PRE_MINUTES = 30
DEFAULT_TAIL_MINUTES = 5


@dataclass(frozen=True)
class GeccoEventInfo:
    """Метаданные выбранного размеченного инцидента GECCO."""

    dataset: str
    year: str
    event_index: int
    start_idx: int
    end_idx: int
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    duration_min: int
    bg_ph: float
    bg_ec_raw: float
    bg_t_water: float
    ec_scale: float
    delta_ph_signed: float
    delta_ph_abs: float
    delta_ec_signed_us: float
    delta_ec_abs_us: float
    min_ph: float
    min_ec_raw: float
    has_dropout: bool
    score: float


def _dataset_year_label(dataset: str | Path) -> str:
    text = str(dataset)
    m = re.search(r"(20\d{2})", text)
    if m:
        return m.group(1)
    return Path(text).stem or text


def load_gecco_source(dataset: str | Path, external: Path = DEFAULT_EXTERNAL_DIR) -> tuple[pd.DataFrame, str]:
    """Загружает датасет GECCO по имени (`gecco2019`/`gecco2018`/`gecco2017`) или пути к папке/CSV."""
    ds_str = str(dataset)
    p = Path(ds_str)
    if p.exists():
        if p.is_dir():
            return load_gecco(p), p.name
        if p.is_file():
            raw = pd.read_csv(p)
            cols = {c: GECCO_MAP[c.strip().lower()] for c in raw.columns if c.strip().lower() in GECCO_MAP}
            time_col = next((c for c in raw.columns if c.strip().lower() in ("time", "timestamp", "date")), None)
            if time_col is None or "label" not in cols.values():
                raise ValueError(f"{p.name}: не найден Time/EVENT, колонки: {list(raw.columns)}")
            df = raw.rename(columns=cols)[list(cols.values())].copy()
            df.index = pd.to_datetime(raw[time_col], utc=True, errors="coerce")
            df = df[df.index.notna()].sort_index()
            df = df[~df.index.duplicated(keep="first")]
            for ch in CHANNELS:
                if ch not in df:
                    df[ch] = float("nan")
            df["label"] = df["label"].astype(str).str.strip().str.lower().isin(("true", "1", "1.0"))
            df.index.name = "ts"
            return df[[*CHANNELS, "label"]], p.stem
    return load_dataset(ds_str, external=external), ds_str


def list_gecco_events(
    df: pd.DataFrame,
    dataset_name: str,
    *,
    pre_minutes: int = DEFAULT_PRE_MINUTES,
    target_ec_us: float = TARGET_EC_BASE_US_CM,
) -> list[GeccoEventInfo]:
    """Извлекает все размеченные события GECCO и статистику ΔpH/ΔEC относительно 30-мин фона."""
    label = df["label"].to_numpy(dtype=bool)
    segs = segments(label)
    year = _dataset_year_label(dataset_name)
    out: list[GeccoEventInfo] = []

    for idx, (s, e) in enumerate(segs):
        bg_lo = max(0, s - pre_minutes)
        bg = df.iloc[bg_lo:s] if s > bg_lo else df.iloc[s : e + 1]
        ev = df.iloc[s : e + 1]

        bg_ph = float(bg["ph"].median()) if bg["ph"].notna().any() else float("nan")
        bg_ec = float(bg["ec"].median()) if bg["ec"].notna().any() else float("nan")
        bg_tw = float(bg["t_water"].median()) if bg["t_water"].notna().any() else float("nan")

        ec_scale = (target_ec_us / bg_ec) if (np.isfinite(bg_ec) and bg_ec > 0.0) else 1.0

        ph_diffs = (ev["ph"] - bg_ph).dropna()
        ec_diffs = ((ev["ec"] * ec_scale) - target_ec_us).dropna()

        if ph_diffs.empty:
            dph_signed, dph_abs = 0.0, 0.0
        else:
            max_i = int(np.argmax(np.abs(ph_diffs.to_numpy(dtype=float))))
            dph_signed = float(ph_diffs.iloc[max_i])
            dph_abs = abs(dph_signed)

        if ec_diffs.empty:
            dec_signed, dec_abs = 0.0, 0.0
        else:
            max_i = int(np.argmax(np.abs(ec_diffs.to_numpy(dtype=float))))
            dec_signed = float(ec_diffs.iloc[max_i])
            dec_abs = abs(dec_signed)

        min_ph = float(ev["ph"].min()) if ev["ph"].notna().any() else float("nan")
        min_ec = float(ev["ec"].min()) if ev["ec"].notna().any() else float("nan")
        has_dropout = (
            not np.isfinite(bg_ph)
            or not np.isfinite(bg_ec)
            or bg_ec <= 0.0
            or ev["ph"].isna().mean() > 0.25
            or ev["ec"].isna().mean() > 0.25
            or (np.isfinite(min_ph) and min_ph < 2.0)
            or (np.isfinite(min_ec) and min_ec <= 0.0)
        )

        # Балансный скор: оба канала (pH и EC) должны иметь заметную дельту
        score = min(dph_abs / 0.10, dec_abs / 20.0) if not has_dropout else -1.0
        out.append(
            GeccoEventInfo(
                dataset=dataset_name,
                year=year,
                event_index=idx,
                start_idx=int(s),
                end_idx=int(e),
                start_ts=df.index[s],
                end_ts=df.index[e],
                duration_min=int(e - s + 1),
                bg_ph=bg_ph,
                bg_ec_raw=bg_ec,
                bg_t_water=bg_tw,
                ec_scale=ec_scale,
                delta_ph_signed=dph_signed,
                delta_ph_abs=dph_abs,
                delta_ec_signed_us=dec_signed,
                delta_ec_abs_us=dec_abs,
                min_ph=min_ph,
                min_ec_raw=min_ec,
                has_dropout=has_dropout,
                score=float(score),
            )
        )
    return out


def _passes_mad_check(
    df: pd.DataFrame,
    ev: GeccoEventInfo,
    mad_params: MadParams,
    *,
    pre_minutes: int = DEFAULT_PRE_MINUTES,
) -> bool:
    """Проверяет, что на 30-мин фоне нет ложных срабатываний, а на инциденте MAD срабатывает за <= 3 мин."""
    if ev.start_idx < pre_minutes or ev.has_dropout:
        return False
    win = df.iloc[ev.start_idx - pre_minutes : ev.end_idx + 1]
    det = MadDetector(mad_params, ("ph", "ec", "t_water"))
    bg_alarms = 0
    ev_first_alarm: int | None = None
    for i, (_, row) in enumerate(win.iterrows()):
        sample = {
            "ph": float(row["ph"]) if np.isfinite(row["ph"]) else None,
            "ec": float(row["ec"]) * ev.ec_scale if np.isfinite(row["ec"]) else None,
            "t_water": float(row["t_water"]) if np.isfinite(row["t_water"]) else None,
        }
        step = det.update(sample)
        if i < pre_minutes:
            if step.state is EdgeState.ALARM:
                bg_alarms += 1
        elif step.state is EdgeState.ALARM and ev_first_alarm is None:
            ev_first_alarm = i - pre_minutes + 1
    return bg_alarms == 0 and ev_first_alarm is not None and ev_first_alarm <= 3


def _pick_auto_event(
    df: pd.DataFrame,
    events: list[GeccoEventInfo],
    mad_params: MadParams,
    *,
    pre_minutes: int = DEFAULT_PRE_MINUTES,
    min_dur: int = 15,
    max_dur: int = 40,
) -> GeccoEventInfo | None:
    """Выбирает наглядное событие 15–40 мин с заметными ΔpH и ΔEC, проходящее проверку MAD."""
    candidates = [
        ev
        for ev in events
        if not ev.has_dropout
        and ev.start_idx >= pre_minutes
        and min_dur <= ev.duration_min <= max_dur
        and ev.delta_ph_abs >= 0.10
        and ev.delta_ec_abs_us >= 20.0
    ]
    candidates.sort(key=lambda ev: (ev.score, ev.delta_ph_abs + ev.delta_ec_abs_us / 100.0), reverse=True)
    for ev in candidates:
        if _passes_mad_check(df, ev, mad_params, pre_minutes=pre_minutes):
            return ev
    return None


def select_gecco_event(
    dataset: str | Path = "gecco2019",
    *,
    event_index: int | None = None,
    external: Path = DEFAULT_EXTERNAL_DIR,
    detector_config: Path = DEFAULT_DETECTOR_CONFIG,
    pre_minutes: int = DEFAULT_PRE_MINUTES,
    tail_minutes: int = DEFAULT_TAIL_MINUTES,
    max_minutes: int | None = None,
    allow_fallback: bool = True,
) -> tuple[pd.DataFrame, GeccoEventInfo, str | None]:
    """Загружает GECCO, выбирает событие (авто или по индексу) и возвращает срез окна + метаданные."""
    mad_params = load_mad_params(detector_config) if detector_config.exists() else MadParams()
    df, ds_name = load_gecco_source(dataset, external=external)
    events = list_gecco_events(df, ds_name, pre_minutes=pre_minutes)
    if not events:
        raise ValueError(f"в датасете {ds_name} не найдено ни одного размеченного события")

    notice: str | None = None
    if event_index is not None:
        if event_index < 0 or event_index >= len(events):
            raise IndexError(f"event_index={event_index} вне диапазона [0, {len(events) - 1}] для {ds_name}")
        chosen = events[event_index]
    else:
        chosen = _pick_auto_event(df, events, mad_params, pre_minutes=pre_minutes)
        if chosen is None and allow_fallback and ds_name == "gecco2019":
            fallback_ds = "gecco2018"
            df_fb, ds_fb = load_gecco_source(fallback_ds, external=external)
            events_fb = list_gecco_events(df_fb, ds_fb, pre_minutes=pre_minutes)
            chosen_fb = _pick_auto_event(df_fb, events_fb, mad_params, pre_minutes=pre_minutes)
            if chosen_fb is not None:
                notice = (
                    "В gecco2019 нет размеченных событий 15–40 мин с заметным ΔpH и ΔEC "
                    "(там в основном аномалии Turb/SAC/PFM при ΔpH <= 0.03); "
                    f"автоматически выбрано событие {ds_fb} #{chosen_fb.event_index}."
                )
                df, ds_name, chosen = df_fb, ds_fb, chosen_fb
        if chosen is None:
            valid = [ev for ev in events if not ev.has_dropout and ev.start_idx >= pre_minutes]
            pool = valid or events
            chosen = max(pool, key=lambda ev: (ev.delta_ph_abs * 10.0 + ev.delta_ec_abs_us / 50.0))

    lo = max(0, chosen.start_idx - pre_minutes)
    hi = min(len(df) - 1, chosen.end_idx + max(0, tail_minutes))
    window_df = df.iloc[lo : hi + 1].copy()
    if max_minutes is not None and max_minutes > 0:
        window_df = window_df.iloc[:max_minutes].copy()
    return window_df, chosen, notice


def build_telemetry_stream(
    window_df: pd.DataFrame,
    event_info: GeccoEventInfo,
    *,
    node: str = "post-1",
    start_ts: float | None = None,
    step_s: float = 60.0,
    detector_params: MadParams | None = None,
) -> list[Telemetry]:
    """Масштабирует окно GECCO в список валидных сообщений `Telemetry`."""
    params = detector_params or MadParams()
    det = MadDetector(params, ("ph", "ec", "t_water"))
    t0 = float(time.time() if start_ts is None else start_ts)
    messages: list[Telemetry] = []

    for seq, (_, row) in enumerate(window_df.iterrows(), start=1):
        ts_val = int(round(t0 + (seq - 1) * step_s))
        ph = round(float(row["ph"]), 4) if np.isfinite(row["ph"]) else None
        tw = round(float(row["t_water"]), 3) if np.isfinite(row["t_water"]) else None
        if np.isfinite(row["ec"]):
            ec25 = round(float(row["ec"]) * event_info.ec_scale, 2)
            temp_for_comp = tw if tw is not None else 25.0
            ec_us = round(ec25 * (1.0 + 0.02 * (temp_for_comp - 25.0)), 2)
        else:
            ec25 = None
            ec_us = None

        step = det.update({"ph": ph, "ec": ec25, "t_water": tw})
        messages.append(
            Telemetry(
                node=node,
                ts=ts_val,
                seq=seq,
                ph=ph,
                ec_us_cm=ec_us,
                ec25_us_cm=ec25,
                t_water_c=tw,
                edge_state=step.state,
            )
        )
    return messages


def format_event_banner(event_info: GeccoEventInfo) -> str:
    """Форматирует стартовую строку для консоли."""
    start_hhmm = event_info.start_ts.strftime("%H:%M")
    end_hhmm = event_info.end_ts.strftime("%H:%M")
    date_str = event_info.start_ts.strftime("%Y-%m-%d")
    return (
        f"реальное событие GECCO {event_info.year} #{event_info.event_index}, "
        f"начало в данных {start_hhmm} "
        f"({date_str} {start_hhmm}..{end_hhmm}, длительность {event_info.duration_min} мин, "
        f"ΔpH {event_info.delta_ph_signed:+.3f}, ΔEC {event_info.delta_ec_signed_us:+.1f} мкСм/см)"
    )


def _safe_print(text: str, *, stream: Any = None) -> None:
    target = sys.stdout if stream is None else stream
    try:
        print(text, file=target, flush=True)
    except UnicodeEncodeError:
        enc = getattr(target, "encoding", None) or "ascii"
        safe = text.encode(enc, errors="replace").decode(enc, errors="replace")
        print(safe, file=target, flush=True)


def run_replay(
    *,
    dataset: str = "gecco2019",
    event_index: int | None = None,
    speed: float = 20.0,
    host: str = "localhost",
    port: int = 1883,
    node: str = "post-1",
    max_minutes: int | None = None,
    prefix: str = "water",
    pre_minutes: int = DEFAULT_PRE_MINUTES,
    tail_minutes: int = DEFAULT_TAIL_MINUTES,
    external: Path = DEFAULT_EXTERNAL_DIR,
    detector_config: Path = DEFAULT_DETECTOR_CONFIG,
) -> int:
    """Загружает инцидент GECCO и публикует его в MQTT-топик `water/<node>/telemetry`."""
    import paho.mqtt.client as mqtt

    mad_params = load_mad_params(detector_config) if detector_config.exists() else MadParams()
    window_df, info, notice = select_gecco_event(
        dataset,
        event_index=event_index,
        external=external,
        detector_config=detector_config,
        pre_minutes=pre_minutes,
        tail_minutes=tail_minutes,
        max_minutes=max_minutes,
    )
    if notice:
        _safe_print(notice, stream=sys.stderr)
    _safe_print(format_event_banner(info), stream=sys.stdout)

    messages = build_telemetry_stream(
        window_df,
        info,
        node=node,
        start_ts=time.time(),
        step_s=0.0,
        detector_params=mad_params,
    )
    if not messages:
        return 0

    connected = threading.Event()
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    def _on_connect(_c: Any, _ud: Any, _flags: Any, rc: Any, _props: Any = None) -> None:
        if rc == 0:
            connected.set()

    client.on_connect = _on_connect
    client.reconnect_delay_set(1, 10)
    client.connect(host, int(port))
    client.loop_start()
    connected.wait(timeout=5.0)

    stop = threading.Event()

    def _sig(*_args: Any) -> None:
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _sig)
        except (ValueError, OSError):
            pass

    topic = f"{prefix}/{node}/telemetry"
    interval_s = (60.0 / float(speed)) if float(speed) > 0.0 else 0.0

    try:
        for idx, base_tel in enumerate(messages):
            if stop.is_set():
                break
            tel = base_tel.model_copy(update={"ts": int(time.time())})
            payload = tel.model_dump_json(exclude={"recv_ts"})
            client.publish(topic, payload)
            if idx + 1 < len(messages) and interval_s > 0.0:
                stop.wait(interval_s)
    finally:
        client.loop_stop()
        client.disconnect()

    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python scripts/replay_gecco.py",
        description="Повтор реального инцидента GECCO в MQTT water/<node>/telemetry",
    )
    ap.add_argument(
        "--event-index",
        type=int,
        default=None,
        help="Индекс размеченного события GECCO (по умолчанию авто-выбор наглядного инцидента)",
    )
    ap.add_argument(
        "--dataset",
        default="gecco2019",
        help="Датасет GECCO (gecco2019, gecco2018, gecco2017 или путь к папке/CSV; по умолчанию gecco2019)",
    )
    ap.add_argument(
        "--speed",
        type=float,
        default=20.0,
        help="Ускорение времени (по умолчанию 20: 1 мин данных = 3 с; 0 — без пауз)",
    )
    ap.add_argument("--host", default="localhost", help="MQTT-брокер (по умолчанию localhost)")
    ap.add_argument("--port", type=int, default=1883, help="Порт MQTT-брокера (по умолчанию 1883)")
    ap.add_argument("--node", default="post-1", help="Имя поста (по умолчанию post-1)")
    ap.add_argument(
        "--max-minutes",
        type=int,
        default=None,
        help="Ограничить длину проигрываемого окна в минутах (удобно для быстрого прогона)",
    )
    ap.add_argument("--prefix", default="water", help="Префикс MQTT-топика (по умолчанию water)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_replay(
        dataset=args.dataset,
        event_index=args.event_index,
        speed=args.speed,
        host=args.host,
        port=args.port,
        node=args.node,
        max_minutes=args.max_minutes,
        prefix=args.prefix,
    )


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    raise SystemExit(main())
