from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def _params_from_yaml(path: Path):
    from riverml.detect.mad import MadParams

    c = yaml.safe_load(path.read_text())
    return MadParams(window=c["window"], k=c["k"], consec=c["consec"], min_channels=c["min_channels"],
                     max_freeze=c["max_freeze"], eps=c["eps"])


def cmd_download(a: argparse.Namespace) -> int:
    from riverml.datasets.download import run

    return 1 if run(Path(a.out), a.only) else 0


def cmd_inspect(a: argparse.Namespace) -> int:
    from riverml.datasets.load import inspect

    print(inspect(Path(a.root)))
    return 0


def _load_for_cli(name: str, external: Path, all_channels: bool = False):
    import pandas as pd

    from riverml.datasets.load import CHANNELS, GECCO_MAP, _pick_gecco_csv, load_dataset

    if not all_channels or not name.startswith("gecco"):
        df = load_dataset(name, external)
        channels = tuple(c for c in CHANNELS if df[c].notna().mean() > 0.5)
        return df, channels

    frames = []
    for p in _pick_gecco_csv(external / name):
        raw = pd.read_csv(p)
        time_col = next((c for c in raw.columns if c.strip().lower() in ("time", "timestamp", "date")), None)
        event_col = next((c for c in raw.columns if c.strip().lower() == "event"), None)
        if time_col is None or event_col is None:
            raise ValueError(f"{p.name}: не нашёл Time/EVENT, колонки: {list(raw.columns)}")

        data: dict[str, pd.Series] = {}
        for col in raw.columns:
            norm = col.strip().lower()
            if col == time_col or col == event_col or not norm or norm.startswith("unnamed"):
                continue
            target = GECCO_MAP.get(norm, col.strip())
            if target == "label":
                continue
            data[target] = pd.to_numeric(raw[col], errors="coerce")

        df_part = pd.DataFrame(data)
        df_part["label"] = raw[event_col].astype(str).str.strip().str.lower().isin(("true", "1", "1.0"))
        df_part.index = pd.to_datetime(raw[time_col], utc=True, errors="coerce")
        frames.append(df_part[df_part.index.notna()])

    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df.index.name = "ts"
    channels = tuple(c for c in df.columns if c != "label" and df[c].notna().mean() > 0.5)
    return df, channels


def cmd_tune(a: argparse.Namespace) -> int:
    from dataclasses import replace

    from riverml.detect.evaluate import export, noise_eps, tune

    df, channels = _load_for_cli(a.dataset, Path(a.external), all_channels=a.all_channels)
    print(f"{a.dataset}: {len(df)} замеров, каналы {channels}, доля событий {df.label.mean():.3%}", file=sys.stderr)
    base = _params_from_yaml(Path(a.config))
    if not a.config_eps:
        est = noise_eps(df, channels, window=base.window)
        channels = tuple(c for c in channels if c in est)
        base = replace(base, eps={**base.eps, **est})
        print(f"каналы {channels}, eps по шуму сенсоров: {est}", file=sys.stderr)
    grid, best = tune(df, channels, base, max_fa_per_hour=a.max_fa)
    print(
        grid.sort_values(["recall", "false_alarms_per_hour", "median_latency_samples"], ascending=[False, True, True])
        .to_string(index=False)
    )
    print(
        f"выбрано: k={best.k}, consec={best.consec}, max_freeze={best.max_freeze} "
        f"→ {export(grid, best, a.dataset, Path(a.out))}",
        file=sys.stderr,
    )
    return 0


def cmd_evaluate(a: argparse.Namespace) -> int:
    """Перенос k/consec/max_freeze на другой датасет; eps пересчитывается по шуму целевого датасета (другие единицы)."""
    from dataclasses import asdict, replace

    from riverml.detect.evaluate import noise_eps, score_events
    from riverml.detect.mad import run_detector

    src = json.loads(Path(a.params).read_text())
    yaml_base = _params_from_yaml(Path(a.config))
    base = replace(
        yaml_base,
        k=float(src["k"]),
        consec=int(src["consec"]),
        max_freeze=int(src.get("max_freeze", yaml_base.max_freeze)),
    )
    rows = []
    for name in a.dataset:
        df, channels = _load_for_cli(name, Path(a.external), all_channels=a.all_channels)
        est = noise_eps(df, channels, window=base.window)
        channels = tuple(c for c in channels if c in est)
        p = replace(base, eps={**base.eps, **est})
        alarm = run_detector(df[list(channels)].to_numpy(float), channels, p) == 2
        rows.append({"dataset": name, **asdict(score_events(alarm, df["label"].to_numpy(bool), df.index))})
    print(
        f"k={base.k} consec={base.consec} max_freeze={base.max_freeze} "
        f"(из {a.params}, подобраны на {src.get('tuned_on')})"
    )
    import pandas as pd
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


def cmd_schemas(a: argparse.Namespace) -> int:
    from riverml.schemas import export_schemas

    for p in export_schemas(Path(a.out)):
        print(p)
    return 0


def cmd_record(a: argparse.Namespace) -> int:
    from riverml.io.record import record

    record(a.session, a.host, a.port)
    return 0


def cmd_label(a: argparse.Namespace) -> int:
    from riverml.io.record import label

    print(json.dumps(label(a.action, a.cls, a.conc, a.note), ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="riverml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download"); p.add_argument("--out", default="data/external")
    p.add_argument("--only", nargs="*", help="gecco2019 gecco2018 gecco2017 hydroshare")
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("inspect"); p.add_argument("root", default="data/external", nargs="?")
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("tune"); p.add_argument("--dataset", default="gecco2019")
    p.add_argument("--external", default="data/external"); p.add_argument("--config", default="configs/detector.yaml")
    p.add_argument("--out", default="exports"); p.add_argument("--max-fa", type=float, default=0.05)
    p.add_argument("--config-eps", action="store_true", help="eps из configs/ вместо оценки по шуму (для своих данных)")
    p.add_argument("--all-channels", action="store_true", help="подключить все числовые каналы GECCO CSV")
    p.set_defaults(fn=cmd_tune)

    p = sub.add_parser("evaluate"); p.add_argument("--dataset", nargs="+", default=["gecco2019"])
    p.add_argument("--params", default="exports/detector_params.json")
    p.add_argument("--external", default="data/external"); p.add_argument("--config", default="configs/detector.yaml")
    p.add_argument("--all-channels", action="store_true", help="подключить все числовые каналы GECCO CSV")
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("schemas"); p.add_argument("--out", default="schemas"); p.set_defaults(fn=cmd_schemas)

    p = sub.add_parser("record"); p.add_argument("--session", required=True)
    p.add_argument("--host", default="localhost"); p.add_argument("--port", type=int, default=1883)
    p.set_defaults(fn=cmd_record)

    p = sub.add_parser("label"); p.add_argument("action", choices=["start", "stop"])
    p.add_argument("--cls"); p.add_argument("--conc"); p.add_argument("--note", default="")
    p.set_defaults(fn=cmd_label)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
