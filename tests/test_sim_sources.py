"""Тесты симуляции отбора проб (sampling.py) и ранжирования источников (sources/rank.py)."""
from __future__ import annotations

import math
import time
from pathlib import Path

import pytest

from riverml.schemas import EventType, Suspect
from riverml.sim.sampling import (
    SamplingConfig,
    analytic_hit_probability,
    lognormal_mean_hours,
    simulate_sampling,
)
from riverml.sources.rank import (
    estimate_release_time,
    estimate_release_two_posts,
    load_sources_config,
    rank_suspects,
)

ROOT = Path(__file__).resolve().parent.parent
SOURCES_YAML = ROOT / "configs" / "sources.yaml"


def test_sampling_mc_matches_analytic_and_is_fast():
    t0 = time.perf_counter()
    res = simulate_sampling(SamplingConfig(n_runs=100_000, seed=42))
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"100k MC runs took too long: {elapsed:.2f}s"

    periods = res["periods"]
    assert [int(p["period_days"]) for p in periods] == [7, 10, 30]

    for p in periods:
        # 10^5 годовых прогонов (~2.4 млн сбросов): расхождение с аналитикой < 0.001
        assert math.isclose(p["p_mc"], p["p_analytic_exact"], abs_tol=1e-3)
        assert math.isclose(p["p_mc"], p["p_analytic"], abs_tol=1e-3)
        assert 0.0 < p["p_mc"] < 1.0
        assert p["expected_missed_per_year_mc"] > 0.0

    # Монотонность по периоду T: чем реже пробы, тем ниже вероятность и больше пропусков
    probs = [p["p_mc"] for p in periods]
    missed = [p["expected_missed_per_year_mc"] for p in periods]
    assert probs[0] > probs[1] > probs[2]
    assert missed[0] < missed[1] < missed[2]

    # Проверка формулы E[d] = m * exp(sigma^2 / 2)
    assert math.isclose(lognormal_mean_hours(2.0, 0.8), 2.0 * math.exp(0.32), rel_tol=1e-12)
    a7 = analytic_hit_probability(2.0, 0.8, 7.0)
    assert a7["p_analytic"] > a7["p_median_ref"]

    # Непрерывный пост (60 с задержки) ловит практически 100% сбросов
    assert res["continuous_post"]["p_detect_mc"] > 0.999


def test_sources_rank_top3_and_schema():
    cfg = load_sources_config(SOURCES_YAML)
    assert len(cfg.sources) >= 6

    for ev_type in (EventType.ACID, EventType.FOAM, EventType.SALT, EventType.TURBID, EventType.WARM):
        suspects = rank_suspects(ev_type, cfg, top_k=3)
        assert 1 <= len(suspects) <= 3
        for s in suspects:
            assert isinstance(s, Suspect)
            assert 0.0 <= s.score <= 1.0
        scores = [s.score for s in suspects]
        assert scores == sorted(scores, reverse=True)

    acid_top3 = rank_suspects("acid", cfg, top_k=3)
    assert len(acid_top3) == 3
    assert acid_top3[0].type in {"tailings", "mine"}
    assert {s.type for s in acid_top3}.issubset({"tailings", "mine", "industrial"})

    foam_top3 = rank_suspects("foam", cfg, top_k=3)
    assert len(foam_top3) == 3
    assert foam_top3[0].type in {"wwtp", "industrial"}

    assert rank_suspects(EventType.NORMAL, cfg, top_k=3) == []


def test_release_time_single_and_two_posts():
    cfg = load_sources_config(SOURCES_YAML)

    # 7.2 км при скорости 3.6 км/ч = 2 часа = 7200 с
    assert estimate_release_time(10_000.0, 7.2, 3.6) == pytest.approx(2_800.0)

    # Два поста: post-1 на 0 км, post-2 на -5 км (ниже по течению).
    # Источник на 6.2 км: до post-1 идти 6.2/3.6 ч = 6200 с, до post-2 идти 11.2/3.6 ч = 11200 с.
    t_true_release = 1_000_000.0
    t_det_1 = t_true_release + (6.2 / 3.6) * 3600.0
    t_det_2 = t_true_release + (11.2 / 3.6) * 3600.0

    acid_top3 = rank_suspects(EventType.ACID, cfg, top_k=3)
    two = estimate_release_two_posts(
        t_det_1,
        t_det_2,
        cfg,
        post_1_km=0.0,
        post_2_km=-5.0,
        suspects=acid_top3,
    )
    assert two["lag_mismatch_s"] == pytest.approx(0.0, abs=1e-6)
    assert two["implied_flow_speed_kmh"] == pytest.approx(3.6, rel=1e-6)

    tail_est = next(e for e in two["estimates"] if e.source_id == "src-tail-1")
    assert tail_est.t_release_post1_s == pytest.approx(t_true_release, abs=1e-6)
    assert tail_est.t_release_post2_s == pytest.approx(t_true_release, abs=1e-6)
    assert tail_est.t_release_s == pytest.approx(t_true_release, abs=1e-6)
    assert tail_est.discrepancy_s == pytest.approx(0.0, abs=1e-6)
