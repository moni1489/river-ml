"""Погодный контекст (Open-Meteo) и определение дневного света с гистерезисом."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml


@dataclass(frozen=True)
class ContextConfig:
    """Параметры погодного контекста, кэша и гистерезиса освещённости."""

    lat: float = 49.95
    lon: float = 82.61
    api_url: str = "https://api.open-meteo.com/v1/forecast"
    cache_path: Path = Path("data/cache/weather.json")
    ttl_minutes: float = 30.0
    timeout_s: float = 5.0
    rain_window_hours: int = 24
    snow_window_hours: int = 72
    temp_threshold_c: float = 0.0
    day_on_threshold: int = 1200
    day_off_threshold: int = 800

    def __post_init__(self) -> None:
        object.__setattr__(self, "cache_path", Path(self.cache_path))
        if self.ttl_minutes < 0:
            raise ValueError("ttl_minutes должен быть >= 0")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s должен быть > 0")
        if self.rain_window_hours < 1 or self.snow_window_hours < 1:
            raise ValueError("окна осадков и снега должны быть >= 1 часа")
        if self.day_on_threshold < self.day_off_threshold:
            raise ValueError("day_on_threshold должен быть >= day_off_threshold")

    @classmethod
    def from_yaml(cls, path: Path | str) -> ContextConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        loc = raw.get("location", raw)
        weather = raw.get("weather", raw)
        daylight = raw.get("daylight", raw)
        return cls(
            lat=float(loc.get("lat", 49.95)),
            lon=float(loc.get("lon", 82.61)),
            api_url=str(weather.get("api_url", "https://api.open-meteo.com/v1/forecast")),
            cache_path=Path(weather.get("cache_path", "data/cache/weather.json")),
            ttl_minutes=float(weather.get("ttl_minutes", 30.0)),
            timeout_s=float(weather.get("timeout_s", 5.0)),
            rain_window_hours=int(weather.get("rain_window_hours", 24)),
            snow_window_hours=int(weather.get("snow_window_hours", 72)),
            temp_threshold_c=float(weather.get("temp_threshold_c", 0.0)),
            day_on_threshold=int(daylight.get("day_on_threshold", 1200)),
            day_off_threshold=int(daylight.get("day_off_threshold", 800)),
        )


@dataclass(frozen=True)
class WeatherContext:
    """Текущая погодная сводка для коррекции уровня тревоги и поля Event.context."""

    rain_mm_24h: float | None = None
    snowmelt: bool = False
    sunrise: float | None = None
    sunset: float | None = None

    def daylight(self, now: float) -> bool | None:
        if self.sunrise is None or self.sunset is None:
            return None
        return bool(self.sunrise <= now <= self.sunset)


def daylight_from_light_raw(
    light_raw: int | None,
    prev_state: bool | None,
    on_threshold: int,
    off_threshold: int,
) -> bool | None:
    """Определяет день/ночь по датчику освещённости с гистерезисом."""
    if light_raw is None:
        return None
    if light_raw >= on_threshold:
        return True
    if light_raw <= off_threshold:
        return False
    if prev_state is not None:
        return prev_state
    return light_raw >= 0.5 * (on_threshold + off_threshold)


def _to_float(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    try:
        f = float(str(val))
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _parse_ts(val: object, utc_offset_s: int = 0) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone(timedelta(seconds=utc_offset_s)))
        return dt.timestamp()
    return None


def _pick_sun_pair(
    pairs: list[tuple[float, float]],
    now: float,
) -> tuple[float | None, float | None]:
    if not pairs:
        return None, None
    for sr, ss in pairs:
        if sr <= now <= ss:
            return sr, ss
    nearby = [
        (sr, ss)
        for sr, ss in pairs
        if abs(now - sr) <= 48.0 * 3600.0 or abs(now - ss) <= 48.0 * 3600.0
    ]
    if not nearby:
        return None, None
    sr, ss = min(nearby, key=lambda p: min(abs(now - p[0]), abs(now - p[1])))
    return sr, ss


def _extract_weather(payload: dict[str, Any], now: float, cfg: ContextConfig) -> WeatherContext:
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError("некорректный ответ Open-Meteo")
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or not isinstance(hourly.get("time"), list):
        raise ValueError("в ответе Open-Meteo отсутствует блок hourly.time")

    utc_offset_s = int(payload.get("utc_offset_seconds") or 0)
    times = [_parse_ts(t, utc_offset_s) for t in hourly["time"]]
    precip_list = hourly.get("precipitation") or []
    snow_list = hourly.get("snowfall") or []
    temp_list = hourly.get("temperature_2m") or []

    rain_start = now - cfg.rain_window_hours * 3600.0
    snow_start = now - cfg.snow_window_hours * 3600.0

    rain_pts: list[tuple[float, float]] = []
    snow_pts: list[tuple[float, float]] = []
    temp_pts: list[tuple[float, float]] = []

    for idx, t in enumerate(times):
        if t is None or t > now:
            continue
        p = _to_float(precip_list[idx]) if idx < len(precip_list) else None
        if p is not None and t >= rain_start:
            rain_pts.append((t, p))
        sf = _to_float(snow_list[idx]) if idx < len(snow_list) else None
        if sf is not None and t >= snow_start:
            snow_pts.append((t, sf))
        tc = _to_float(temp_list[idx]) if idx < len(temp_list) else None
        if tc is not None and t >= snow_start:
            temp_pts.append((t, tc))

    rain_pts.sort(key=lambda item: item[0])
    snow_pts.sort(key=lambda item: item[0])
    temp_pts.sort(key=lambda item: item[0])

    if len(rain_pts) > cfg.rain_window_hours:
        rain_pts = rain_pts[-cfg.rain_window_hours :]
    if len(snow_pts) > cfg.snow_window_hours:
        snow_pts = snow_pts[-cfg.snow_window_hours :]

    rain_mm_24h = round(sum(v for _, v in rain_pts), 6) if rain_pts else None
    snow_sum = sum(v for _, v in snow_pts) if snow_pts else 0.0
    latest_temp = temp_pts[-1][1] if temp_pts else None
    snowmelt = bool(snow_pts and snow_sum > 0.0 and latest_temp is not None and latest_temp > cfg.temp_threshold_c)

    daily = payload.get("daily")
    sun_pairs: list[tuple[float, float]] = []
    if isinstance(daily, dict):
        sr_list = daily.get("sunrise") or []
        ss_list = daily.get("sunset") or []
        for sr_raw, ss_raw in zip(sr_list, ss_list):
            sr = _parse_ts(sr_raw, utc_offset_s)
            ss = _parse_ts(ss_raw, utc_offset_s)
            if sr is not None and ss is not None and sr <= ss:
                sun_pairs.append((sr, ss))

    sunrise, sunset = _pick_sun_pair(sun_pairs, now)
    return WeatherContext(
        rain_mm_24h=rain_mm_24h,
        snowmelt=snowmelt,
        sunrise=sunrise,
        sunset=sunset,
    )


class WeatherClient:
    """Клиент Open-Meteo с файловым кэшем, TTL и отказоустойчивым fallback."""

    def __init__(
        self,
        cfg: ContextConfig | None = None,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.cfg = cfg or ContextConfig()
        self._http_client = http_client

    def _read_cache(self) -> dict[str, Any] | None:
        path = self.cfg.cache_path
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict) or not isinstance(data.get("payload"), dict):
            return None
        return data

    def _write_cache(self, fetched_at: float, payload: dict[str, Any]) -> None:
        path = self.cfg.cache_path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            envelope = {
                "fetched_at": float(fetched_at),
                "lat": self.cfg.lat,
                "lon": self.cfg.lon,
                "payload": payload,
            }
            path.write_text(json.dumps(envelope, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def _is_fresh(self, cache: dict[str, Any], now: float) -> bool:
        fetched_at = _to_float(cache.get("fetched_at"))
        if fetched_at is None:
            return False
        if _to_float(cache.get("lat")) != self.cfg.lat or _to_float(cache.get("lon")) != self.cfg.lon:
            return False
        age = now - fetched_at
        return 0.0 <= age <= self.cfg.ttl_minutes * 60.0

    def _fetch_open_meteo(self) -> dict[str, Any]:
        params = {
            "latitude": self.cfg.lat,
            "longitude": self.cfg.lon,
            "hourly": "precipitation,snowfall,temperature_2m",
            "daily": "sunrise,sunset",
            "past_days": 3,
            "forecast_days": 2,
            "timezone": "UTC",
            "timeformat": "unixtime",
        }
        if self._http_client is not None:
            resp = self._http_client.get(self.cfg.api_url, params=params, timeout=self.cfg.timeout_s)
        else:
            resp = httpx.get(self.cfg.api_url, params=params, timeout=self.cfg.timeout_s)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            raise ValueError("ответ Open-Meteo не является JSON-объектом")
        return payload

    def get_context(self, now: float | None = None) -> WeatherContext:
        """Возвращает погодный контекст на время `now` (из свежего кэша, API или stale-кэша)."""
        now_ts = float(now if now is not None else time.time())
        cached = self._read_cache()

        if cached is not None and self._is_fresh(cached, now_ts):
            try:
                return _extract_weather(cached["payload"], now_ts, self.cfg)
            except Exception:
                pass

        try:
            payload = self._fetch_open_meteo()
            weather = _extract_weather(payload, now_ts, self.cfg)
            self._write_cache(now_ts, payload)
            return weather
        except Exception:
            if cached is not None:
                try:
                    return _extract_weather(cached["payload"], now_ts, self.cfg)
                except Exception:
                    pass
            return WeatherContext()
