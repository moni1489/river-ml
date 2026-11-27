"""Преобразование записи камеры (`camera.jsonl`) в размеченную сессию для обучения классификатора.

Пример:
    uv run python scripts/label_from_schedule.py \\
        --camera data/turbid.jsonl --cls turbid --doses 60,120,180 --auto \\
        --out data/sessions_real/turbid
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

SIGNAL_BY_CLASS: dict[str, tuple[str, str]] = {
    "turbid": ("turbidity_raw", "turbidity"),
    "color": ("dE_raw", "dE"),
    "foam": ("foam_frac_raw", "foam_frac"),
}


def parse_doses(raw: str) -> list[float]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("Список --doses не должен быть пустым")
    doses = [float(p) for p in parts]
    if any(d <= 0 for d in doses):
        raise ValueError(f"Все смещения --doses должны быть > 0: {doses}")
    if any(b <= a for a, b in zip(doses, doses[1:])):
        raise ValueError(f"Смещения --doses должны строго возрастать: {doses}")
    return doses


def detect_step_offsets(
    rel_ts: np.ndarray,
    values: np.ndarray,
    scheduled_offsets: Sequence[float],
    *,
    search_window_s: float = 35.0,
    half_window_frames: int = 5,
    min_gap_s: float = 8.0,
) -> list[float]:
    """Ищет фактические моменты ступенек в окрестности каждого планового времени по скачку медианы окна."""
    n = len(rel_ts)
    if n < 3:
        return [float(d) for d in scheduled_offsets]

    w = max(2, int(half_window_frames))
    scores = np.full(n, -np.inf, dtype=np.float64)
    for i in range(1, n):
        lo = max(0, i - w)
        hi = min(n, i + w)
        if i - lo < 1 or hi - i < 1:
            continue
        med_before = float(np.median(values[lo:i]))
        med_after = float(np.median(values[i:hi]))
        scores[i] = med_after - med_before

    detected: list[float] = []
    prev_t = float(rel_ts[0]) + min_gap_s
    t_max = float(rel_ts[-1]) - min_gap_s

    for idx_k, sched in enumerate(scheduled_offsets):
        remaining = len(scheduled_offsets) - idx_k - 1
        upper_bound = t_max - remaining * min_gap_s
        lo_t = max(prev_t, float(sched) - search_window_s)
        hi_t = min(upper_bound, float(sched) + search_window_s)

        mask = (rel_ts >= lo_t) & (rel_ts <= hi_t) & np.isfinite(scores)
        if not mask.any():
            chosen_t = float(min(max(float(sched), prev_t), max(prev_t, upper_bound)))
            detected.append(chosen_t)
            prev_t = chosen_t + min_gap_s
            continue

        cand_indices = np.flatnonzero(mask)
        best_i = int(cand_indices[int(np.argmax(scores[cand_indices]))])

        # Уточняем до первого кадра в малой окрестности пика, перешагнувшего середину между медианами до/после
        med_before = float(np.median(values[max(0, best_i - w) : best_i]))
        med_after = float(np.median(values[best_i : min(n, best_i + w)]))
        mid = 0.5 * (med_before + med_after)
        refined_i = best_i
        if med_after > med_before:
            for j in range(max(1, best_i - 2), min(n, best_i + 3)):
                if rel_ts[j] >= lo_t and rel_ts[j] <= hi_t and values[j] >= mid:
                    refined_i = j
                    break

        chosen_t = float(rel_ts[refined_i])
        detected.append(chosen_t)
        prev_t = chosen_t + min_gap_s

    return detected


def build_session(
    camera_path: Path,
    cls: str,
    doses: Sequence[float],
    out_dir: Path,
    *,
    auto: bool = False,
    max_duration: float | None = None,
    search_window_s: float = 35.0,
    window_frames: int = 5,
) -> tuple[list[float], list[dict]]:
    """Читает `camera.jsonl`, строит метки и сохраняет `camera.jsonl` + `labels.jsonl` в `out_dir`."""
    rows = [json.loads(line) for line in camera_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Пустой файл камеры: {camera_path}")

    t0 = float(rows[0]["recv_ts"])
    if max_duration is not None:
        rows = [r for r in rows if (float(r["recv_ts"]) - t0) <= float(max_duration) + 1e-9]
    if not rows:
        raise ValueError(f"После обрезки max_duration={max_duration} не осталось кадров")

    rel_ts = np.asarray([float(r["recv_ts"]) - t0 for r in rows], dtype=np.float64)
    t_end = float(rows[-1]["recv_ts"])

    if auto:
        primary, fallback = SIGNAL_BY_CLASS.get(cls, ("dE_raw", "dE"))
        vals = np.asarray(
            [float(r[primary]) if r.get(primary) is not None else float(r[fallback]) for r in rows],
            dtype=np.float64,
        )
        step_offsets = detect_step_offsets(
            rel_ts,
            vals,
            doses,
            search_window_s=search_window_s,
            half_window_frames=window_frames,
        )
    else:
        step_offsets = [float(d) for d in doses]

    sid = out_dir.name
    boundaries = [t0, *(t0 + d for d in step_offsets), t_end + 1e-3]
    labels: list[dict] = []

    labels.append(
        {
            "session": sid,
            "t0": boundaries[0],
            "t1": boundaries[1],
            "cls": "normal",
            "conc": None,
            "note": "baseline",
        }
    )
    for k in range(1, len(boundaries) - 1):
        labels.append(
            {
                "session": sid,
                "t0": boundaries[k],
                "t1": boundaries[k + 1],
                "cls": cls,
                "conc": f"conc{k}",
                "note": "auto" if auto else "schedule",
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "camera.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    (out_dir / "labels.jsonl").write_text(
        "\n".join(json.dumps(rec, ensure_ascii=False) for rec in labels) + "\n",
        encoding="utf-8",
    )
    return step_offsets, labels


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Разметка camera.jsonl в сессию по расписанию доз")
    ap.add_argument("--camera", type=Path, required=True, help="Путь к исходному camera.jsonl")
    ap.add_argument("--cls", required=True, help="Класс загрязнения (turbid, color, foam, ...)")
    ap.add_argument("--doses", default="60,120,180", help="Моменты доз в секундах от начала через запятую")
    ap.add_argument("--out", type=Path, required=True, help="Выходной каталог сессии")
    ap.add_argument("--auto", action="store_true", help="Сдвигать границы к фактическому скачку медианы")
    ap.add_argument("--max-duration", type=float, default=None, help="Обрезать запись до указанной длительности, с")
    ap.add_argument("--search-window", type=float, default=35.0, help="Радиус поиска ступеньки вокруг дозы, с")
    ap.add_argument("--window-frames", type=int, default=5, help="Полуокно (кадров) для скачка медианы")
    a = ap.parse_args(argv)

    doses = parse_doses(a.doses)
    offsets, labels = build_session(
        a.camera,
        a.cls,
        doses,
        a.out,
        auto=a.auto,
        max_duration=a.max_duration,
        search_window_s=a.search_window,
        window_frames=a.window_frames,
    )
    if a.auto:
        print(f"{a.out.name} (--auto): найдены ступеньки (с от t0): {[round(x, 2) for x in offsets]}")
    else:
        print(f"{a.out.name} (schedule): границы (с от t0): {[round(x, 2) for x in offsets]}")
    for rec in labels:
        t0_rel = rec["t0"] - labels[0]["t0"]
        t1_rel = rec["t1"] - labels[0]["t0"]
        print(f"  {rec['cls']} ({rec['conc']}): [{t0_rel:.1f}s, {t1_rel:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
