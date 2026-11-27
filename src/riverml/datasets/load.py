"""Приведение внешних датасетов к единому формату.

Единый формат: DataFrame, индекс — UTC DatetimeIndex (`ts`),
колонки из CHANNELS (отсутствующие — NaN) и `label` (bool, True = событие).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CHANNELS = ("ph", "ec", "t_water", "turb")

# GECCO (Thüringer Fernwasserversorgung):
#   2017/2018: Time, Tp, Cl, pH, Redox, Leit, Trueb, Cl_2, Fm, Fm_2, EVENT
#   2019:      Time, Tp, pH, Cond, Turb, SAC, PFM, Event
GECCO_MAP = {
    "tp": "t_water", "ph": "ph",
    "leit": "ec", "cond": "ec",
    "trueb": "turb", "turb": "turb",
    "event": "label",
}


def _pick_gecco_csv(root: Path) -> list[Path]:
    csvs = sorted(root.glob("*.csv"))  # только верхний уровень: ResourcePackage не трогаем
    if not csvs:
        raise FileNotFoundError(f"нет CSV в {root} — сначала `make download`")
    full = [p for p in csvs if "_all_" in p.name]
    if full:
        return full[:1]
    parts = [p for p in csvs if any(s in p.name for s in ("train", "test", "valid"))]
    return parts or csvs


def load_gecco(root: Path) -> pd.DataFrame:
    frames = []
    for p in _pick_gecco_csv(root):
        raw = pd.read_csv(p)
        cols = {c: GECCO_MAP[c.strip().lower()] for c in raw.columns if c.strip().lower() in GECCO_MAP}
        time_col = next((c for c in raw.columns if c.strip().lower() in ("time", "timestamp", "date")), None)
        if time_col is None or "label" not in cols.values():
            raise ValueError(f"{p.name}: не нашёл Time/EVENT, колонки: {list(raw.columns)}")
        df = raw.rename(columns=cols)[list(cols.values())].copy()
        df.index = pd.to_datetime(raw[time_col], utc=True, errors="coerce")
        frames.append(df[df.index.notna()])
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    for ch in CHANNELS:
        if ch not in df:
            df[ch] = float("nan")
    df["label"] = df["label"].astype(str).str.strip().str.lower().isin(("true", "1", "1.0"))
    df.index.name = "ts"
    return df[[*CHANNELS, "label"]]


def load_dataset(name: str, external: Path = Path("data/external")) -> pd.DataFrame:
    if name.startswith("gecco"):
        return load_gecco(external / name)
    raise ValueError(f"нет загрузчика для {name!r}; для HydroShare сначала `make inspect`")


def inspect(root: Path, max_files: int = 40) -> str:
    """Сводка по всем CSV: размер, колонки. Нужна, чтобы написать загрузчик HydroShare."""
    lines = []
    for p in sorted(root.rglob("*.csv"))[:max_files]:
        try:
            head = pd.read_csv(p, nrows=5)
            lines.append(f"{p.relative_to(root)}  {p.stat().st_size / 1e6:.1f} MB\n    {list(head.columns)}")
        except (pd.errors.ParserError, UnicodeDecodeError) as e:
            lines.append(f"{p.relative_to(root)}  не читается: {e}")
    return "\n".join(lines) or f"CSV в {root} не найдено"
