import json
import math
from pathlib import Path

import httpx
import joblib
import numpy as np
import pytest

from riverml.alarm.levels import AlarmConfig
from riverml.context import ContextConfig, WeatherClient, WeatherContext
from riverml.models.baseline import LGBMDiurnalBaseline
from riverml.models.rules import RuleClassifier
from riverml.schemas import CameraFeatures, Context, EdgeState, Event, EventType, Level, Telemetry
from riverml.service import NodePipeline, RiverService, load_mad_params, main as service_main

ROOT = Path(__file__).resolve().parents[1]


def _make_open_meteo_payload(
    now: float,
    *,
    rain_24h: float = 0.0,
    snow_72h: float = 0.0,
    temp_c: float = 5.0,
    sunrise_offset_s: float = -3600.0,
    sunset_offset_s: float = 3600.0,
) -> dict:
    # 96 прошлых/текущих часов (t0-95h .. t0) + 6 будущих часов прогноза (игнорируются в сумме за 24/72 ч)
    base_hour = math.floor(now / 3600.0) * 3600.0
    times = [int(base_hour + i * 3600) for i in range(-95, 7)]
    precip = [0.0] * len(times)
    snow = [0.0] * len(times)
    temp = [temp_c] * len(times)

    # Распределяем rain_24h по последним 24 часам до now (индексы -30..-7: ровно base_hour-23h .. base_hour)
    idx_now = times.index(int(base_hour))
    for k in range(idx_now - 23, idx_now + 1):
        precip[k] = rain_24h / 24.0
    # Старый дождь за пределами 24 ч не должен попадать в rain_mm_24h
    precip[0] = 50.0
    # Будущий прогноз не должен попадать в rain_mm_24h
    precip[-1] = 100.0

    # Снег в окне 72 ч (например за 30 ч до now)
    snow[idx_now - 30] = snow_72h

    return {
        "utc_offset_seconds": 0,
        "hourly": {
            "time": times,
            "precipitation": precip,
            "snowfall": snow,
            "temperature_2m": temp,
        },
        "daily": {
            "sunrise": [int(now + sunrise_offset_s)],
            "sunset": [int(now + sunset_offset_s)],
        },
    }


def _write_acid_session(
    session_dir: Path,
    t0: float,
    *,
    light_raw: int | None = None,
    step_offset: float = 120.0,
    total_s: int = 270,
) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    tel_lines: list[str] = []
    cam_lines: list[str] = []
    for seq, dt in enumerate(range(0, total_s + 1, 5), start=1):
        ts = t0 + dt
        is_step = dt >= step_offset
        ph = (7.2 - 1.2 if is_step else 7.2) + float(rng.normal(0, 0.005))
        ec = (520.0 if is_step else 400.0) + float(rng.normal(0, 1.5))
        t_water = 14.0 + float(rng.normal(0, 0.01))
        tel = Telemetry(
            node="post-1",
            ts=int(ts),
            seq=seq,
            ph=ph,
            ec_us_cm=ec,
            t_water_c=t_water,
            light_raw=light_raw,
            edge_state=EdgeState.ALARM if is_step else EdgeState.NORMAL,
            recv_ts=ts,
        )
        tel_lines.append(tel.model_dump_json())

        cam = CameraFeatures(
            node="post-1",
            recv_ts=ts + 0.1,
            L=55.0,
            a=1.0,
            b=2.0,
            dE=2.5 if is_step else 0.2,
            turbidity=0.05 if is_step else 0.0,
            foam_frac=0.0,
            texture=10.0,
            frame=f"frames/{seq:04d}.jpg",
        )
        cam_lines.append(cam.model_dump_json())

    (session_dir / "telemetry.jsonl").write_text("\n".join(tel_lines) + "\n", encoding="utf-8")
    (session_dir / "camera.jsonl").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")


def _write_test_context_yaml(path: Path, cache_path: Path) -> Path:
    path.write_text(
        "\n".join(
            [
                "location:",
                "  lat: 49.95",
                "  lon: 82.61",
                "weather:",
                f"  cache_path: {cache_path.as_posix()}",
                "  ttl_minutes: 30",
                "  timeout_s: 5.0",
                "  rain_window_hours: 24",
                "  snow_window_hours: 72",
                "  temp_threshold_c: 0.0",
                "daylight:",
                "  day_on_threshold: 1200",
                "  day_off_threshold: 800",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_context_config_yaml_defaults():
    cfg = ContextConfig.from_yaml(ROOT / "configs" / "context.yaml")
    assert cfg.lat == pytest.approx(49.95)
    assert cfg.lon == pytest.approx(82.61)
    assert cfg.ttl_minutes == pytest.approx(30.0)
    assert cfg.timeout_s == pytest.approx(5.0)
    assert cfg.snow_window_hours == 72
    assert cfg.temp_threshold_c == pytest.approx(0.0)
    assert cfg.day_on_threshold > cfg.day_off_threshold


def test_weather_client_rain_snowmelt_and_ttl(tmp_path: Path):
    now = 1_700_000_000.0
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert float(request.url.params["latitude"]) == pytest.approx(49.95)
        assert float(request.url.params["longitude"]) == pytest.approx(82.61)
        payload = _make_open_meteo_payload(now, rain_24h=12.0, snow_72h=3.5, temp_c=2.0)
        return httpx.Response(200, json=payload)

    cfg = ContextConfig(cache_path=tmp_path / "weather.json", ttl_minutes=30.0, timeout_s=5.0)
    client = WeatherClient(cfg, http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    w1 = client.get_context(now)
    assert calls == 1
    assert w1.rain_mm_24h == pytest.approx(12.0)
    assert w1.snowmelt is True
    assert w1.daylight(now) is True

    # В пределах TTL (10 минут) берём из кэша без HTTP-запроса
    w2 = client.get_context(now + 600.0)
    assert calls == 1
    assert w2.rain_mm_24h == pytest.approx(12.0)

    # После истечения TTL (35 минут) запрашиваем снова
    client.get_context(now + 35 * 60.0)
    assert calls == 2


def test_service_replay_rain_downgrades_orange_and_daylight_sunrise_hysteresis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    t0 = 1_700_000_000.0
    session_dir = tmp_path / "session"
    out_path = tmp_path / "events.jsonl"
    ctx_yaml = _write_test_context_yaml(tmp_path / "context.yaml", tmp_path / "cache" / "weather.json")
    _write_acid_session(session_dir, t0, light_raw=None)

    def fake_get(url: str, *, params=None, timeout=None):
        assert timeout == pytest.approx(5.0)
        payload = _make_open_meteo_payload(
            t0,
            rain_24h=12.0,
            snow_72h=0.0,
            temp_c=8.0,
            sunrise_offset_s=-3600.0,
            sunset_offset_s=3600.0,
        )
        return httpx.Response(200, json=payload, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)

    rc = service_main(
        [
            "--replay",
            str(session_dir),
            "--speed",
            "0",
            "--out",
            str(out_path),
            "--rules",
            str(ROOT / "configs" / "rules.yaml"),
            "--detector-config",
            str(ROOT / "configs" / "detector.yaml"),
            "--alarm-config",
            str(ROOT / "configs" / "alarm.yaml"),
            "--context-config",
            str(ctx_yaml),
        ]
    )
    assert rc == 0
    events = [Event.model_validate_json(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(events) >= 2
    assert all(ev.level is not Level.ORANGE for ev in events)
    assert any(ev.level is Level.YELLOW and ev.context.downgraded is True for ev in events)
    for ev in events:
        assert ev.context.rain_mm_24h == pytest.approx(12.0)
        assert ev.context.snowmelt is False
        assert ev.context.daylight is True

    # Проверка daylight ночью по sunrise/sunset (нет light_raw) и переключения по light_raw с гистерезисом
    cfg = ContextConfig.from_yaml(ctx_yaml)
    pipe = NodePipeline(
        "post-1",
        load_mad_params(ROOT / "configs" / "detector.yaml"),
        AlarmConfig.from_yaml(ROOT / "configs" / "alarm.yaml"),
        RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml"),
        context_cfg=cfg,
        heartbeat_s=0.0,
    )
    night_weather = WeatherContext(rain_mm_24h=0.0, snowmelt=False, sunrise=t0 + 3600.0, sunset=t0 + 36000.0)
    assert night_weather.daylight(t0) is False

    # Разгоняем сигнал в YELLOW, проверяем daylight из sunrise/sunset vs light_raw с гистерезисом
    seq = 0
    for dt in range(0, 120, 5):
        ts = t0 + dt
        seq += 1
        pipe.ingest_telemetry(Telemetry(node="post-1", ts=int(ts), seq=seq, ph=7.2, ec_us_cm=400.0, t_water_c=14.0, recv_ts=ts))
        pipe.step(ts, context=Context(rain_mm_24h=0.0, snowmelt=False, daylight=night_weather.daylight(ts)))

    def step_with_light(ts: float, light_raw: int | None) -> Event | None:
        nonlocal seq
        seq += 1
        pipe.ingest_telemetry(
            Telemetry(
                node="post-1",
                ts=int(ts),
                seq=seq,
                ph=6.0,
                ec_us_cm=520.0,
                t_water_c=14.0,
                light_raw=light_raw,
                recv_ts=ts,
            )
        )
        return pipe.step(ts, context=Context(rain_mm_24h=0.0, snowmelt=False, daylight=night_weather.daylight(ts)))

    # Прогреваем enter_s=10s без light_raw -> используется Open-Meteo (ночь -> daylight=False)
    ev_night = None
    for dt in (120, 125, 130):
        ev_night = step_with_light(t0 + dt, None)
    assert ev_night is not None and ev_night.context.daylight is False

    # Появился light_raw >= 1200 -> день (True) вопреки ночному sunrise/sunset
    ev_day = step_with_light(t0 + 135, 1300)
    assert ev_day is not None and ev_day.context.daylight is True

    # В зоне гистерезиса (800 < 1000 < 1200) состояние остаётся True
    ev_hold_day = step_with_light(t0 + 140, 1000)
    assert ev_hold_day is not None and ev_hold_day.context.daylight is True

    # Падение <= 800 -> False
    ev_dark = step_with_light(t0 + 145, 750)
    assert ev_dark is not None and ev_dark.context.daylight is False

    # Снова в зоне гистерезиса (1000) -> остаётся False
    ev_hold_dark = step_with_light(t0 + 150, 1000)
    assert ev_hold_dark is not None and ev_hold_dark.context.daylight is False


def test_service_offline_no_cache_and_stale_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    t0 = 1_700_000_000.0
    session_dir = tmp_path / "session"
    _write_acid_session(session_dir, t0)

    def offline_get(url: str, *, params=None, timeout=None):
        raise httpx.ConnectError("offline", request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", offline_get)

    # 1. Нет сети и нет кэша -> сервис не падает, context пустой
    cache_path = tmp_path / "cache" / "weather.json"
    ctx_yaml = _write_test_context_yaml(tmp_path / "context.yaml", cache_path)
    out_empty = tmp_path / "events_empty.jsonl"
    rc = service_main(
        [
            "--replay",
            str(session_dir),
            "--speed",
            "0",
            "--out",
            str(out_empty),
            "--rules",
            str(ROOT / "configs" / "rules.yaml"),
            "--detector-config",
            str(ROOT / "configs" / "detector.yaml"),
            "--alarm-config",
            str(ROOT / "configs" / "alarm.yaml"),
            "--context-config",
            str(ctx_yaml),
        ]
    )
    assert rc == 0
    events_empty = [
        Event.model_validate_json(line)
        for line in out_empty.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(ev.level is Level.ORANGE for ev in events_empty)
    for ev in events_empty:
        assert ev.context.rain_mm_24h is None
        assert ev.context.snowmelt is False
        assert ev.context.daylight is None
        assert ev.context.downgraded is False

    # 2. Нет сети, но есть протухший кэш (2 часа > 30 мин TTL) -> отдаётся stale-кэш
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    stale_envelope = {
        "fetched_at": t0 - 7200.0,
        "lat": 49.95,
        "lon": 82.61,
        "payload": _make_open_meteo_payload(t0, rain_24h=12.0, snow_72h=0.0, temp_c=7.0),
    }
    cache_path.write_text(json.dumps(stale_envelope), encoding="utf-8")

    out_stale = tmp_path / "events_stale.jsonl"
    rc2 = service_main(
        [
            "--replay",
            str(session_dir),
            "--speed",
            "0",
            "--out",
            str(out_stale),
            "--rules",
            str(ROOT / "configs" / "rules.yaml"),
            "--detector-config",
            str(ROOT / "configs" / "detector.yaml"),
            "--alarm-config",
            str(ROOT / "configs" / "alarm.yaml"),
            "--context-config",
            str(ctx_yaml),
        ]
    )
    assert rc2 == 0
    events_stale = [
        Event.model_validate_json(line)
        for line in out_stale.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(ev.context.downgraded is True and ev.context.rain_mm_24h == pytest.approx(12.0) for ev in events_stale)


def test_service_baseline_lgbm_fallback_and_residuals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_path = ROOT / "exports" / "models" / "baseline_lgbm.pkl"
    assert model_path.exists(), "ожидается файл exports/models/baseline_lgbm.pkl от bench_baseline.py"
    lgbm_model: LGBMDiurnalBaseline = joblib.load(model_path)

    mad_params = load_mad_params(ROOT / "configs" / "detector.yaml")
    alarm_cfg = AlarmConfig.from_yaml(ROOT / "configs" / "alarm.yaml")
    classifier = RuleClassifier.from_yaml(ROOT / "configs" / "rules.yaml")

    pipe = NodePipeline(
        "post-1",
        mad_params,
        alarm_cfg,
        classifier,
        baseline_model=lgbm_model,
        baseline_mode="lgbm",
    )

    # Синтетический суточный ход 15-мин точек (96 шагов в сутках)
    rng = np.random.default_rng(7)
    t0 = 1_700_000_000.0
    n_slots = 115
    for i in range(n_slots):
        ts = t0 + i * 900.0
        hour_utc = (ts % 86400.0) / 3600.0
        mst_hour = (hour_utc - 7.0) % 24.0
        phase = 2.0 * math.pi * (mst_hour - 8.0) / 24.0
        ph = 8.2 + 0.3 * math.sin(phase) + float(rng.normal(0.0, 0.005))
        t_water = 12.0 + 2.5 * math.sin(phase) + float(rng.normal(0.0, 0.03))
        tel = Telemetry(
            node="post-1",
            ts=int(ts),
            seq=i + 1,
            ph=ph,
            ec_us_cm=420.0,
            t_water_c=t_water,
            recv_ts=ts,
        )
        pipe.ingest_telemetry(tel)
        sample, _, _ = pipe._detector_sample(ts)

        if i < 96:
            # Пока истории меньше 96 прошлых слотов -> автоматический fallback на raw (none)
            assert sample["ph"] == pytest.approx(ph)
            assert sample["t_water"] == pytest.approx(t_water)
        else:
            # На достаточной истории -> остатки x - expected существенно меньше самого уровня
            assert abs(sample["ph"]) < 1.0
            assert abs(sample["t_water"]) < 5.0
            assert sample["ph"] != pytest.approx(ph)
            assert sample["t_water"] != pytest.approx(t_water)

        ev = pipe.step(ts, context=Context())
        if i >= 112:
            assert ev is None, "нормальный суточный ход с lgbm baseline не должен давать ложных тревог"

    # После прогрева на достаточной истории подаём 2 мин нормы (5s) для 2-мин базы FeatureWindow, затем сброс кислоты
    base_ts = t0 + n_slots * 900.0
    for k in range(25):
        ts = base_ts + k * 5.0
        pipe.ingest_telemetry(
            Telemetry(
                node="post-1",
                ts=int(ts),
                seq=n_slots + k + 1,
                ph=8.2,
                ec_us_cm=420.0,
                t_water_c=12.0,
                recv_ts=ts,
            )
        )
        pipe.step(ts, context=Context())

    acid_events: list[Event] = []
    for k in range(25, 35):
        ts = base_ts + k * 5.0
        pipe.ingest_telemetry(
            Telemetry(
                node="post-1",
                ts=int(ts),
                seq=n_slots + k + 1,
                ph=6.5,
                ec_us_cm=550.0,
                t_water_c=12.0,
                recv_ts=ts,
            )
        )
        ev = pipe.step(ts, context=Context())
        if ev is not None:
            acid_events.append(ev)
    assert any(ev.event_type is EventType.ACID for ev in acid_events)

    # Проверка CLI replay с --baseline lgbm (короткая сессия -> безопасный fallback без падения)
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, *, params=None, timeout=None: httpx.Response(
            200,
            json=_make_open_meteo_payload(t0, rain_24h=0.0),
            request=httpx.Request("GET", url),
        ),
    )
    session_dir = tmp_path / "short_session"
    out_path = tmp_path / "events_lgbm.jsonl"
    ctx_yaml = _write_test_context_yaml(tmp_path / "context.yaml", tmp_path / "weather.json")
    _write_acid_session(session_dir, t0)

    rc = service_main(
        [
            "--replay",
            str(session_dir),
            "--speed",
            "0",
            "--out",
            str(out_path),
            "--rules",
            str(ROOT / "configs" / "rules.yaml"),
            "--detector-config",
            str(ROOT / "configs" / "detector.yaml"),
            "--alarm-config",
            str(ROOT / "configs" / "alarm.yaml"),
            "--context-config",
            str(ctx_yaml),
            "--baseline",
            "lgbm",
            "--baseline-model",
            str(model_path),
        ]
    )
    assert rc == 0
    events = [Event.model_validate_json(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(ev.event_type is EventType.ACID for ev in events)
