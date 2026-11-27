"""Генерация артефактов для презентации и экспорта:
- exports/sampling_sim.json
- exports/sampling_sim.png
- exports/sources.json
"""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from riverml.schemas import EventType
from riverml.sim.sampling import SamplingConfig, run_sampling_analysis
from riverml.sources.rank import (
    estimate_release_for_sources,
    estimate_release_two_posts,
    load_sources_config,
    rank_suspects,
)

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ROOT / "exports"
SOURCES_CFG_PATH = ROOT / "configs" / "sources.yaml"


def _iso(ts_s: float) -> str:
    return datetime.fromtimestamp(ts_s, tz=timezone.utc).isoformat()


def build_sources_export() -> dict:
    cfg = load_sources_config(SOURCES_CFG_PATH)
    by_id = {s.id: s for s in cfg.sources}

    rankings: dict[str, list[dict]] = {}
    for ev_type in EventType:
        if ev_type is EventType.NORMAL:
            continue
        suspects = rank_suspects(ev_type, cfg, top_k=3, normalize="sum")
        rankings[ev_type.value] = [
            {
                **s.model_dump(),
                "name": by_id[s.id].name,
                "river_km": by_id[s.id].river_km,
            }
            for s in suspects
        ]

    # Пример оценки времени сброса (acid): пост-1 (0 км) и пост-2 (-5 км ниже по течению).
    acid_suspects = rank_suspects(EventType.ACID, cfg, top_k=3, normalize="sum")
    t_detect_1_s = datetime(2026, 5, 10, 12, 0, 0, tzinfo=timezone.utc).timestamp()
    # При v = 3.6 км/ч волна проходит 5 км до post-2 за 5000 с (~1.389 ч); добавим 120 с шума течения.
    t_detect_2_s = t_detect_1_s + 5120.0

    single_post = [
        {**asdict(est), "t_release_iso": _iso(est.t_release_s)}
        for est in estimate_release_for_sources(t_detect_1_s, cfg, acid_suspects)
    ]
    two_posts_raw = estimate_release_two_posts(
        t_detect_1_s,
        t_detect_2_s,
        cfg,
        post_1_km=0.0,
        post_2_km=-5.0,
        suspects=acid_suspects,
    )
    two_posts = {
        **{k: v for k, v in two_posts_raw.items() if k != "estimates"},
        "t_detect_1_iso": _iso(t_detect_1_s),
        "t_detect_2_iso": _iso(t_detect_2_s),
        "estimates": [
            {
                **asdict(est),
                "t_release_post1_iso": _iso(est.t_release_post1_s),
                "t_release_post2_iso": _iso(est.t_release_post2_s),
                "t_release_iso": _iso(est.t_release_s),
            }
            for est in two_posts_raw["estimates"]
        ],
    }

    return {
        "note": "Координаты (lat, lon) и перечень объектов в configs/sources.yaml являются заглушкой до заполнения командой.",
        "params": {
            "decay_length_km": cfg.decay_length_km,
            "flow_speed_kmh": cfg.flow_speed_kmh,
            "n_sources": len(cfg.sources),
        },
        "sources": [asdict(s) for s in cfg.sources],
        "top3_by_event_type": rankings,
        "release_time_examples": {
            "event_type": "acid",
            "single_post": {
                "post": "post-1",
                "t_detect_s": t_detect_1_s,
                "t_detect_iso": _iso(t_detect_1_s),
                "estimates": single_post,
            },
            "two_posts": two_posts,
        },
    }


def main() -> None:
    EXPORTS.mkdir(parents=True, exist_ok=True)

    run_sampling_analysis(
        json_out=EXPORTS / "sampling_sim.json",
        png_out=EXPORTS / "sampling_sim.png",
        cfg=SamplingConfig(),
    )

    sources_payload = build_sources_export()
    (EXPORTS / "sources.json").write_text(
        json.dumps(sources_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
