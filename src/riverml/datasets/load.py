"""Приведение внешних датасетов к единому формату.

Единый формат: DataFrame, индекс — UTC DatetimeIndex (`ts`),
колонки из CHANNELS (отсутствующие — NaN) и `label` (bool, True = событие).
Для HydroShare дополнительно добавляется колонка `label_class` (код аномалии или "normal").
"""
from __future__ import annotations

import zipfile
from datetime import timedelta, timezone
from pathlib import Path

import numpy as np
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

# HydroShare Logan River Observatory (Utah): LocalDateTime хранится в фиксированном MST (UTC-7, без DST).
HYDROSHARE_SUBDIR = Path("hydroshare_qc") / "61a71043bc5240bea4baf3ec18872e9d" / "data" / "contents"
HYDROSHARE_TZ = timezone(timedelta(hours=-7))
HYDROSHARE_MAP = {
    "pH": "ph",
    "SpCond": "ec",
    "WaterTemp_EXO": "t_water",
    "TurbMed": "turb",
}
HYDROSHARE_CLASSES = {
    0: "normal",
    1: "MNT",
    2: "CAL",
    3: "LDC",
    4: "CS",
    5: "PF",
    6: "SLM",
    7: "LWL",
    8: "VIN",
}
# Детерминированный приоритет при одновременных аномалиях в разных каналах:
# сбои питания/оборудования и физические вмешательства важнее дрейфа/сдвига и общего VIN.
HYDROSHARE_PRIORITY = ("PF", "SLM", "LWL", "CAL", "MNT", "LDC", "CS", "VIN")
_PRIORITY_RANK = {cls: i for i, cls in enumerate(HYDROSHARE_PRIORITY)}
_NORMAL_RANK = len(HYDROSHARE_PRIORITY)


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


def _hydroshare_root(external: Path) -> Path:
    std = external / HYDROSHARE_SUBDIR
    if std.is_dir():
        return std
    hs = external / "hydroshare_qc"
    if hs.is_dir():
        for p in sorted(hs.rglob("contents")):
            if p.is_dir() and "__MACOSX" not in p.parts:
                return p
        return hs
    return external


def _find_hydroshare_raw(root: Path, site: str, year: int | str) -> Path:
    fname = f"RawAquatic_{site}_{year}.csv"
    candidates = [
        root / "InputDatasets" / "Raw_data" / "RawAquatic" / fname,
        root / "InputDatasets" / "InputDatasets" / "Raw_data" / "RawAquatic" / fname,
    ]
    for p in candidates:
        if p.is_file():
            return p
    for p in sorted(root.rglob(fname)):
        if "__MACOSX" not in p.parts and p.is_file():
            return p
    raise FileNotFoundError(f"не найден {fname} в {root}")


def _read_hydroshare_file2(root: Path, var: str, site: str, year: int | str) -> pd.DataFrame | None:
    folder = f"{var}_{site}_{year}"
    fname = "File_2_Final_labeling_with_class_dictionary.csv"
    candidates = [
        root / "Results" / folder / fname,
        root / "Results" / "Results" / folder / fname,
        root / folder / fname,
    ]
    for p in candidates:
        if p.is_file():
            return pd.read_csv(p, comment="#", usecols=["LocalDateTime", "Label", "class"])
    zp = root / "Results.zip"
    if zp.is_file():
        with zipfile.ZipFile(zp) as zf:
            names = set(zf.namelist())
            for inner in (f"Results/{folder}/{fname}", f"{folder}/{fname}"):
                if inner in names:
                    with zf.open(inner) as f:
                        return pd.read_csv(f, comment="#", usecols=["LocalDateTime", "Label", "class"])
    return None


def _mst_to_utc_index(series: pd.Series) -> tuple[pd.DatetimeIndex, np.ndarray]:
    dt = pd.to_datetime(series, errors="coerce")
    valid = dt.notna().to_numpy()
    idx = pd.DatetimeIndex(dt[valid]).tz_localize(HYDROSHARE_TZ).tz_convert("UTC").as_unit("ns")
    return idx, valid


def load_hydroshare(site: str, year: int | str, external: Path = Path("data/external")) -> pd.DataFrame:
    """Загружает ряд RawAquatic и объединяет разметку File_2 по каналам CHANNELS.

    При конфликте разных кодов аномалий в одной точке выбирается класс с наивысшим
    приоритетом по ``HYDROSHARE_PRIORITY`` (``PF > SLM > LWL > CAL > MNT > LDC > CS > VIN``).
    """
    root = _hydroshare_root(external)
    raw = pd.read_csv(_find_hydroshare_raw(root, site, year), na_values=["-9999"])
    if "LocalDateTime" not in raw.columns:
        raise ValueError(f"в RawAquatic_{site}_{year}.csv нет колонки LocalDateTime")

    raw_idx, valid = _mst_to_utc_index(raw["LocalDateTime"])
    raw = raw.loc[valid].copy()
    raw.index = raw_idx
    raw = raw.sort_index()
    raw = raw[~raw.index.duplicated(keep="first")]

    channels_df = pd.DataFrame(index=raw.index)
    for hs_col, ch in HYDROSHARE_MAP.items():
        if hs_col in raw.columns:
            channels_df[ch] = pd.to_numeric(raw[hs_col], errors="coerce")
        else:
            channels_df[ch] = float("nan")

    class_series: list[pd.Series] = []
    for hs_var in HYDROSHARE_MAP:
        f2 = _read_hydroshare_file2(root, hs_var, site, year)
        if f2 is None:
            continue
        f2_idx, f2_valid = _mst_to_utc_index(f2["LocalDateTime"])
        f2 = f2.loc[f2_valid].copy()
        f2.index = f2_idx
        f2 = f2.sort_index()
        f2 = f2[~f2.index.duplicated(keep="first")]
        cls_num = pd.to_numeric(f2["class"], errors="coerce").fillna(0).astype(int)
        mapped = cls_num.map(HYDROSHARE_CLASSES)
        fallback = f2["Label"].fillna("normal").astype(str).str.strip()
        codes = mapped.where(mapped.notna(), fallback).where(cls_num != 0, "normal")
        class_series.append(codes)

    if not class_series:
        raise FileNotFoundError(f"не найдена разметка File_2 для {site} {year} в {root}")

    idx = channels_df.index
    for s in class_series:
        idx = idx.union(s.index)
    idx = idx.sort_values()

    df = channels_df.reindex(idx)
    rank = np.full(len(idx), _NORMAL_RANK, dtype=np.int16)
    for s in class_series:
        aligned = s.reindex(idx, fill_value="normal")
        var_rank = aligned.map(_PRIORITY_RANK).fillna(_NORMAL_RANK).to_numpy(dtype=np.int16)
        rank = np.minimum(rank, var_rank)

    code_lookup = np.array([*HYDROSHARE_PRIORITY, "normal"], dtype=object)
    df["label"] = rank < _NORMAL_RANK
    df["label_class"] = pd.Series(code_lookup[rank], index=idx, dtype=object)
    df.index.name = "ts"
    return df[[*CHANNELS, "label", "label_class"]]


def load_dataset(name: str, external: Path = Path("data/external")) -> pd.DataFrame:
    if name.startswith("gecco"):
        return load_gecco(external / name)
    if name.startswith("hydroshare:"):
        parts = name.split(":")
        if len(parts) != 3 or not parts[1] or not parts[2]:
            raise ValueError(f"ожидался формат 'hydroshare:<site>:<year>', получено: {name!r}")
        return load_hydroshare(parts[1], parts[2], external)
    raise ValueError(f"нет загрузчика для {name!r}")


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
