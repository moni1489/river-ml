"""Генератор синтетических сессий в формате `riverml.io.record`.

Создаёт сессии `data/sessions_synth/<sid>/{telemetry.jsonl, camera.jsonl, labels.jsonl}`
с шагом 1 Гц:
  - 120 с нормы;
  - 3 возрастающие концентрации (`low`, `medium`, `high`) по 120 с каждая.

На слабой концентрации (`low`) целевой сдвиг располагается на грани порогов
`configs/rules.yaml`, чтобы метрика `F1` по слабой концентрации оставалась информативной.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from riverml.schemas import CameraFeatures, EdgeState, Telemetry

CLASSES: tuple[str, ...] = ("acid", "alkali", "salt", "turbid", "color", "foam", "warm")
CONCENTRATIONS: tuple[str, ...] = ("low", "medium", "high")

NORM_S = 120
CONC_S = 120
TOTAL_S = NORM_S + len(CONCENTRATIONS) * CONC_S  # 480 с


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _generate_session(
    cls: str,
    idx: int,
    rng: np.random.Generator,
    base_ts: float,
) -> tuple[str, list[dict], list[dict], list[dict]]:
    sid = f"synth_{cls}_{idx:02d}"
    node = f"synth-{idx:02d}"

    # Случайный базовый уровень воды (дрейф между сессиями)
    base_ph = float(rng.uniform(6.8, 7.8))
    base_ec25 = float(rng.uniform(250.0, 650.0))
    base_t = float(rng.uniform(10.0, 22.0))
    base_L = float(rng.uniform(55.0, 75.0))
    base_a = float(rng.uniform(-3.0, 3.0))
    base_b = float(rng.uniform(0.0, 8.0))
    base_turb = float(rng.uniform(0.02, 0.08))
    base_foam = float(rng.uniform(0.001, 0.005))
    base_tex = float(rng.uniform(12.0, 28.0))

    # Задержка реакции датчика: экспоненциальное сглаживание с tau ~ 10-20 с
    tau_tel = float(rng.uniform(10.0, 20.0))
    tau_cam = float(rng.uniform(10.0, 20.0))
    alpha_tel = 1.0 - math.exp(-1.0 / tau_tel)
    alpha_cam = 1.0 - math.exp(-1.0 / tau_cam)

    # Целевые сдвиги по 3 концентрациям (low — чуть выше или на грани порога rules.yaml)
    # Направление цветового сдвига в Lab для color
    hue_vec = rng.normal(0.0, 1.0, size=3)
    hue_vec[0] = -abs(hue_vec[0]) * 0.5  # краситель обычно чуть затемняет L
    hue_norm = float(np.linalg.norm(hue_vec)) or 1.0
    hue_dir = hue_vec / hue_norm

    targets: dict[str, dict[str, float]] = {}
    for conc in CONCENTRATIONS:
        t_cfg: dict[str, float] = {
            "d_ph": 0.0,
            "rel_ec25": 0.0,
            "d_t": 0.0,
            "d_turb": 0.0,
            "d_de": 0.0,
            "d_foam": 0.0,
        }
        if cls == "acid":
            if conc == "low":
                t_cfg["d_ph"] = -float(rng.uniform(0.28, 0.36))
            elif conc == "medium":
                t_cfg["d_ph"] = -float(rng.uniform(0.75, 1.10))
            else:
                t_cfg["d_ph"] = -float(rng.uniform(1.60, 2.30))
                t_cfg["rel_ec25"] = float(rng.uniform(0.04, 0.10))
        elif cls == "alkali":
            if conc == "low":
                t_cfg["d_ph"] = float(rng.uniform(0.28, 0.36))
            elif conc == "medium":
                t_cfg["d_ph"] = float(rng.uniform(0.75, 1.10))
            else:
                t_cfg["d_ph"] = float(rng.uniform(1.60, 2.30))
                t_cfg["rel_ec25"] = float(rng.uniform(0.04, 0.10))
        elif cls == "salt":
            if conc == "low":
                t_cfg["rel_ec25"] = float(rng.uniform(0.14, 0.19))
            elif conc == "medium":
                t_cfg["rel_ec25"] = float(rng.uniform(0.38, 0.55))
            else:
                t_cfg["rel_ec25"] = float(rng.uniform(0.90, 1.35))
            t_cfg["d_ph"] = float(rng.uniform(-0.04, 0.04))
        elif cls == "turbid":
            if conc == "low":
                t_cfg["d_turb"] = float(rng.uniform(0.14, 0.19))
                t_cfg["d_de"] = float(rng.uniform(2.5, 4.5))
            elif conc == "medium":
                t_cfg["d_turb"] = float(rng.uniform(0.32, 0.45))
                t_cfg["d_de"] = float(rng.uniform(5.0, 8.0))
            else:
                t_cfg["d_turb"] = float(rng.uniform(0.58, 0.78))
                t_cfg["d_de"] = float(rng.uniform(8.5, 13.0))
        elif cls == "color":
            if conc == "low":
                t_cfg["d_de"] = float(rng.uniform(7.5, 9.8))
            elif conc == "medium":
                t_cfg["d_de"] = float(rng.uniform(16.0, 24.0))
            else:
                t_cfg["d_de"] = float(rng.uniform(32.0, 46.0))
            t_cfg["d_turb"] = float(rng.uniform(0.005, 0.03))
        elif cls == "foam":
            if conc == "low":
                t_cfg["d_foam"] = float(rng.uniform(0.018, 0.028))
            elif conc == "medium":
                t_cfg["d_foam"] = float(rng.uniform(0.06, 0.11))
            else:
                t_cfg["d_foam"] = float(rng.uniform(0.16, 0.28))
        elif cls == "warm":
            if conc == "low":
                t_cfg["d_t"] = float(rng.uniform(1.85, 2.45))
            elif conc == "medium":
                t_cfg["d_t"] = float(rng.uniform(4.2, 6.0))
            else:
                t_cfg["d_t"] = float(rng.uniform(8.5, 12.0))
        targets[conc] = t_cfg

    # Состояние экспоненциально сглаженных истинных величин
    s_ph = base_ph
    s_ec25 = base_ec25
    s_t = base_t
    s_L = base_L
    s_a = base_a
    s_b = base_b
    s_turb = base_turb
    s_foam = base_foam

    tel_rows: list[dict] = []
    cam_rows: list[dict] = []

    for sec in range(TOTAL_S):
        if sec < NORM_S:
            tgt = {"d_ph": 0.0, "rel_ec25": 0.0, "d_t": 0.0, "d_turb": 0.0, "d_de": 0.0, "d_foam": 0.0}
        else:
            c_idx = min((sec - NORM_S) // CONC_S, len(CONCENTRATIONS) - 1)
            tgt = targets[CONCENTRATIONS[c_idx]]

        tgt_ph = base_ph + tgt["d_ph"]
        tgt_ec25 = base_ec25 * (1.0 + tgt["rel_ec25"])
        tgt_t = base_t + tgt["d_t"]
        tgt_L = base_L + tgt["d_de"] * float(hue_dir[0])
        tgt_a = base_a + tgt["d_de"] * float(hue_dir[1])
        tgt_b = base_b + tgt["d_de"] * float(hue_dir[2])
        tgt_turb = _clamp(base_turb + tgt["d_turb"], 0.0, 1.0)
        tgt_foam = _clamp(base_foam + tgt["d_foam"], 0.0, 1.0)

        s_ph += alpha_tel * (tgt_ph - s_ph)
        s_ec25 += alpha_tel * (tgt_ec25 - s_ec25)
        s_t += alpha_tel * (tgt_t - s_t)
        s_L += alpha_cam * (tgt_L - s_L)
        s_a += alpha_cam * (tgt_a - s_a)
        s_b += alpha_cam * (tgt_b - s_b)
        s_turb += alpha_cam * (tgt_turb - s_turb)
        s_foam += alpha_cam * (tgt_foam - s_foam)

        # Измерительный шум
        ph_meas = _clamp(s_ph + float(rng.normal(0.0, 0.015)), 0.0, 14.0)
        ec25_meas = max(1.0, s_ec25 + float(rng.normal(0.0, 0.006 * base_ec25)))
        t_meas = s_t + float(rng.normal(0.0, 0.04))
        ec_raw = ec25_meas * (1.0 + 0.02 * (t_meas - 25.0))

        L_meas = _clamp(s_L + float(rng.normal(0.0, 0.35)), 0.0, 100.0)
        a_meas = s_a + float(rng.normal(0.0, 0.35))
        b_meas = s_b + float(rng.normal(0.0, 0.35))
        dE_meas = math.sqrt((L_meas - base_L) ** 2 + (a_meas - base_a) ** 2 + (b_meas - base_b) ** 2)
        turb_meas = _clamp(s_turb + float(rng.normal(0.0, 0.008)), 0.0, 1.0)
        foam_meas = _clamp(s_foam + float(rng.normal(0.0, 0.002)), 0.0, 1.0)
        tex_meas = max(0.0, base_tex + 120.0 * foam_meas + 30.0 * turb_meas + float(rng.normal(0.0, 1.0)))

        recv_ts = base_ts + float(sec)
        tel_msg = Telemetry(
            node=node,
            ts=int(recv_ts),
            seq=sec,
            ph=round(ph_meas, 4),
            ec_us_cm=round(ec_raw, 3),
            ec25_us_cm=round(ec25_meas, 3),
            t_water_c=round(t_meas, 3),
            light_raw=int(_clamp(650.0 - 400.0 * turb_meas + float(rng.normal(0.0, 5.0)), 50.0, 1023.0)),
            edge_state=EdgeState.NORMAL,
            recv_ts=recv_ts,
        )
        tel_obj = tel_msg.model_dump()
        tel_obj["topic"] = f"water/{node}/telemetry"
        tel_rows.append(tel_obj)

        cam_msg = CameraFeatures(
            node=node,
            recv_ts=recv_ts,
            L=round(L_meas, 3),
            a=round(a_meas, 3),
            b=round(b_meas, 3),
            dE=round(dE_meas, 3),
            turbidity=round(turb_meas, 4),
            foam_frac=round(foam_meas, 4),
            texture=round(tex_meas, 3),
            frame=None,
        )
        cam_obj = cam_msg.model_dump()
        cam_obj["topic"] = f"water/{node}/camera"
        cam_rows.append(cam_obj)

    labels: list[dict] = []
    for c_idx, conc in enumerate(CONCENTRATIONS):
        t0 = base_ts + float(NORM_S + c_idx * CONC_S)
        t1 = t0 + float(CONC_S)
        labels.append(
            {
                "session": sid,
                "t0": t0,
                "t1": t1,
                "cls": cls,
                "conc": conc,
                "note": f"synthetic {cls} {conc}",
            }
        )

    return sid, tel_rows, cam_rows, labels


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_sessions(
    out_dir: Path | str,
    *,
    per_class: int = 4,
    seed: int = 42,
    base_ts: float = 1700000000.0,
) -> list[Path]:
    """Генерирует `len(CLASSES) * per_class` синтетических сессий в `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    created: list[Path] = []
    session_counter = 0
    for cls in CLASSES:
        for idx in range(1, per_class + 1):
            sess_ts = base_ts + session_counter * 1000.0
            sid, tel_rows, cam_rows, labels = _generate_session(cls, idx, rng, sess_ts)
            sdir = out / sid
            sdir.mkdir(parents=True, exist_ok=True)
            _write_jsonl(sdir / "telemetry.jsonl", tel_rows)
            _write_jsonl(sdir / "camera.jsonl", cam_rows)
            _write_jsonl(sdir / "labels.jsonl", labels)
            created.append(sdir)
            session_counter += 1
    return created


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Генератор синтетических сессий river-ml")
    ap.add_argument("--out", type=Path, default=Path("data/sessions_synth"), help="Папка вывода сессий")
    ap.add_argument("--per-class", type=int, default=4, help="Число сессий на каждый из 7 классов")
    ap.add_argument("--seed", type=int, default=42, help="Seed генератора случайных чисел")
    args = ap.parse_args(argv)

    created = generate_sessions(args.out, per_class=args.per_class, seed=args.seed)
    print(f"Сгенерировано {len(created)} сессий ({len(CLASSES)} классов × {args.per_class}) в {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
