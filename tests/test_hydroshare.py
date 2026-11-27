import pandas as pd
import pytest

from riverml.datasets.load import HYDROSHARE_SUBDIR, load_dataset, load_hydroshare
from riverml.detect.evaluate import noise_eps, score_events


def _write_file2(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Class Dictionary of the anomalyies label:\n"
        "# 0: normal\n"
        "LocalDateTime,V_QC0,V_QC1,Label,class\n"
    )
    body = "\n".join(f"{ts},{v},{v},{lab},{cls}" for ts, v, lab, cls in rows)
    path.write_text(header + body + "\n", encoding="utf-8")


@pytest.fixture
def hydroshare_external(tmp_path):
    contents = tmp_path / HYDROSHARE_SUBDIR
    raw_dir = contents / "InputDatasets" / "Raw_data" / "RawAquatic"
    raw_dir.mkdir(parents=True)

    site, year = "LR_Test_AA", 2024
    # Включаем переходы DST в США (2024-03-10 02:00 и 2024-11-03 01:00), -9999, дубль и пропуск строки (PF).
    timestamps = [
        "2024-03-10 01:45:00",
        "2024-03-10 02:00:00",
        "2024-03-10 02:00:00",  # дубль: должен сохраниться первый
        "2024-03-10 02:15:00",
        "2024-11-03 01:00:00",
        "2024-11-03 01:15:00",
    ]
    raw_df = pd.DataFrame(
        {
            "LocalDateTime": timestamps,
            "BattVolt": [12.5] * 6,
            "EXOVolt": [12.4] * 6,
            "ODO": [10.0] * 6,
            "Stage": [40.0] * 6,
            "pH": [8.10, 8.12, 9.99, -9999, 8.15, 8.16],
            "SpCond": [400.0, 405.0, 999.0, 402.0, 410.0, 412.0],
            "WaterTemp_EXO": [5.0, 5.1, 99.0, 5.2, 5.3, 5.4],
            "TurbMed": [1.1, 1.2, 9.9, 1.3, 1.4, 1.5],
        }
    )
    raw_df.to_csv(raw_dir / f"RawAquatic_{site}_{year}.csv", index=False)

    # В разметке есть ещё одна точка (2024-03-10 02:30:00), отсутствующая в RawAquatic (PF).
    grid_ts = [
        "2024-03-10 01:45:00",
        "2024-03-10 02:00:00",
        "2024-03-10 02:15:00",
        "2024-03-10 02:30:00",
        "2024-11-03 01:00:00",
        "2024-11-03 01:15:00",
    ]
    results = contents / "Results"
    _write_file2(
        results / f"pH_{site}_{year}" / "File_2_Final_labeling_with_class_dictionary.csv",
        [
            (grid_ts[0], 8.10, "", 0),
            (grid_ts[1], 8.12, "VIN", 8),  # конфликт со SpCond(CS) -> победит CS
            (grid_ts[2], "", "LDC", 3),    # конфликт со SpCond(LDC) -> LDC
            (grid_ts[3], "", "PF", 5),     # пропуск в RawAquatic -> PF
            (grid_ts[4], 8.15, "MNT", 1),  # конфликт с SpCond(CAL) -> CAL
            (grid_ts[5], 8.16, "", 0),
        ],
    )
    _write_file2(
        results / f"SpCond_{site}_{year}" / "File_2_Final_labeling_with_class_dictionary.csv",
        [
            (grid_ts[0], 400.0, "", 0),
            (grid_ts[1], 405.0, "CS", 4),
            (grid_ts[2], 402.0, "LDC", 3),
            (grid_ts[3], "", "PF", 5),
            (grid_ts[4], 410.0, "CAL", 2),
            (grid_ts[5], 412.0, "", 0),
        ],
    )
    _write_file2(
        results / f"WaterTemp_EXO_{site}_{year}" / "File_2_Final_labeling_with_class_dictionary.csv",
        [
            (grid_ts[0], 5.0, "", 0),
            (grid_ts[1], 5.1, "", 0),
            (grid_ts[2], 5.2, "SLM", 6),  # конфликт с LDC -> победит SLM
            (grid_ts[3], "", "PF", 5),
            (grid_ts[4], 5.3, "", 0),
            (grid_ts[5], 5.4, "", 0),
        ],
    )
    # Аномалии в неиспользуемом канале (Stage) не должны попадать в label каналов CHANNELS
    _write_file2(
        results / f"Stage_{site}_{year}" / "File_2_Final_labeling_with_class_dictionary.csv",
        [(ts, 40.0, "VIN" if i == 0 else "", 8 if i == 0 else 0) for i, ts in enumerate(grid_ts)],
    )
    return tmp_path


def test_hydroshare_loader_timezone_channels_and_conflicts(hydroshare_external):
    df = load_dataset("hydroshare:LR_Test_AA:2024", external=hydroshare_external)

    assert list(df.columns) == ["ph", "ec", "t_water", "turb", "label", "label_class"]
    assert df.index.name == "ts"
    assert str(df.index.tz) == "UTC"
    assert df["label"].dtype == bool
    assert len(df) == 6

    # MST = UTC-7 без перевода часов (DST)
    expected_ts = pd.DatetimeIndex(
        [
            "2024-03-10 08:45:00+00:00",
            "2024-03-10 09:00:00+00:00",
            "2024-03-10 09:15:00+00:00",
            "2024-03-10 09:30:00+00:00",
            "2024-11-03 08:00:00+00:00",
            "2024-11-03 08:15:00+00:00",
        ],
        name="ts",
    ).as_unit("ns")
    pd.testing.assert_index_equal(df.index, expected_ts)

    # Дубликат отброшен по первому значению, -9999 -> NaN, пропуск из File_2 -> NaN
    assert df.iloc[1]["ph"] == pytest.approx(8.12)
    assert pd.isna(df.iloc[2]["ph"])
    assert pd.isna(df.iloc[3]["ec"])

    # Приоритет конфликтов и нормальные точки
    assert df["label"].tolist() == [False, True, True, True, True, False]
    assert df["label_class"].tolist() == ["normal", "CS", "SLM", "PF", "CAL", "normal"]


def test_hydroshare_loader_nested_layout_and_errors(hydroshare_external):
    df = load_hydroshare("LR_Test_AA", 2024, external=hydroshare_external)
    eps = noise_eps(df, ("ph", "ec"))
    assert set(eps) == {"ph", "ec"}
    m = score_events(df["label"].to_numpy(), df["label"].to_numpy(), df.index, tol=1)
    assert m.recall == pytest.approx(1.0)

    with pytest.raises(ValueError, match="hydroshare:<site>:<year>"):
        load_dataset("hydroshare:LR_Test_AA", external=hydroshare_external)
    with pytest.raises(FileNotFoundError):
        load_hydroshare("MISSING_SITE", 2024, external=hydroshare_external)
