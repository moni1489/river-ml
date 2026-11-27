"""Симуляция «минуты вместо недель»: плановый отбор проб vs непрерывный пост.

Модель:
- Аварийные сбросы приходят как пуассоновский поток с интенсивностью
  ``lambda_per_month`` (по умолчанию 2.0 сброса/месяц, где 1 месяц = 365/12 дней,
  т.е. 24 сброса в год).
- Длительность каждого сброса D ~ LogNormal(mu = ln(median_hours), sigma).
- Плановый отбор: мгновенная проба раз в T дней (T in {7, 10, 30})
  со случайной фазой phi ~ Uniform(0, T).
- Непрерывный пост: задержка обнаружения ``post_delay_s`` (по умолчанию 60 с
  из replay-теста сервиса; позже заменяется измеренной).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class SamplingConfig:
    """Параметры симуляции планового отбора проб и непрерывного поста."""

    lambda_per_month: float = 2.0
    median_hours: float = 2.0
    sigma: float = 0.8
    month_days: float = 365.0 / 12.0
    year_days: float = 365.0
    periods_days: tuple[float, ...] = (7.0, 10.0, 30.0)
    post_delay_s: float = 60.0
    n_runs: int = 100_000
    seed: int = 42

    def __post_init__(self) -> None:
        if self.lambda_per_month <= 0:
            raise ValueError("lambda_per_month must be > 0")
        if self.median_hours <= 0:
            raise ValueError("median_hours must be > 0")
        if self.sigma < 0:
            raise ValueError("sigma must be >= 0")
        if self.month_days <= 0 or self.year_days <= 0:
            raise ValueError("month_days and year_days must be > 0")
        if not self.periods_days or any(p <= 0 for p in self.periods_days):
            raise ValueError("periods_days must contain positive values")
        if self.post_delay_s < 0:
            raise ValueError("post_delay_s must be >= 0")
        if self.n_runs <= 0:
            raise ValueError("n_runs must be > 0")


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def lognormal_mean_hours(median_hours: float, sigma: float) -> float:
    """Математическое ожидание длительности E[d] = m * exp(sigma^2 / 2)."""
    return float(median_hours) * math.exp(0.5 * float(sigma) ** 2)


def analytic_hit_probability(
    median_hours: float,
    sigma: float,
    period_days: float,
) -> dict[str, float]:
    """Аналитическая вероятность попадания планового отбора в сброс.

    Возвращает:
    - ``p_analytic``: линейная аппроксимация ``min(1, E[d] / T_hours)``;
    - ``p_analytic_exact``: точное ``E[min(d / T_hours, 1)]`` для логнормального закона;
    - ``p_median_ref``: справочная оценка ``min(1, median / T_hours)`` (занижает риск, т.к. E[d] > median).
    """
    t_hours = float(period_days) * 24.0
    mean_h = lognormal_mean_hours(median_hours, sigma)
    p_approx = min(1.0, mean_h / t_hours)
    p_median = min(1.0, float(median_hours) / t_hours)

    if sigma == 0.0:
        p_exact = p_approx
    else:
        z0 = (math.log(t_hours) - math.log(median_hours)) / sigma
        p_exact = (mean_h / t_hours) * _norm_cdf(z0 - sigma) + _norm_cdf(-z0)
        p_exact = min(1.0, max(0.0, p_exact))

    return {
        "p_analytic": p_approx,
        "p_analytic_exact": p_exact,
        "p_median_ref": p_median,
    }


def simulate_sampling(cfg: SamplingConfig | None = None) -> dict[str, Any]:
    """Векторизованная Монте-Карло симуляция пуассоновских сбросов (n_runs годовых прогонов)."""
    cfg = cfg or SamplingConfig()
    rng = np.random.default_rng(cfg.seed)

    horizon_hours = cfg.year_days * 24.0
    expected_spills_per_year = cfg.lambda_per_month * (cfg.year_days / cfg.month_days)
    expected_duration_hours = lognormal_mean_hours(cfg.median_hours, cfg.sigma)

    # Генерируем число сбросов за 1 год для каждого из n_runs прогонов.
    counts = rng.poisson(expected_spills_per_year, size=cfg.n_runs)
    total_spills = int(counts.sum())
    if total_spills == 0:
        raise RuntimeError("Zero simulated spills; increase n_runs or lambda_per_month")

    run_id = np.repeat(np.arange(cfg.n_runs, dtype=np.int32), counts)
    t_start = rng.uniform(0.0, horizon_hours, size=total_spills)
    durations_h = rng.lognormal(
        mean=math.log(cfg.median_hours),
        sigma=cfg.sigma,
        size=total_spills,
    )

    # Непрерывный пост: сброс замечен, если длительность >= post_delay_s.
    post_delay_h = cfg.post_delay_s / 3600.0
    if post_delay_h == 0.0:
        p_cont_analytic = 1.0
    elif cfg.sigma == 0.0:
        p_cont_analytic = 1.0 if cfg.median_hours >= post_delay_h else 0.0
    else:
        z_delay = (math.log(post_delay_h) - math.log(cfg.median_hours)) / cfg.sigma
        p_cont_analytic = _norm_cdf(-z_delay)
    cont_hits = durations_h >= post_delay_h
    p_cont_mc = float(cont_hits.mean())

    periods_out: list[dict[str, Any]] = []
    for period_days in cfg.periods_days:
        t_hours = float(period_days) * 24.0
        analytic = analytic_hit_probability(cfg.median_hours, cfg.sigma, period_days)

        # Случайная фаза отбора в [0, T_hours) для каждого годового прогона.
        phases = rng.uniform(0.0, t_hours, size=cfg.n_runs)
        # Расстояние от начала сброса до ближайшей пробы phi + k * T >= t_start.
        dist_to_sample = (phases[run_id] - t_start) % t_hours
        hits = dist_to_sample <= durations_h

        p_mc = float(hits.mean())
        mc_se = math.sqrt(p_mc * (1.0 - p_mc) / total_spills)

        hits_per_run = np.bincount(run_id[hits], minlength=cfg.n_runs)
        missed_per_run = counts - hits_per_run

        p_analytic = analytic["p_analytic"]
        p_exact = analytic["p_analytic_exact"]
        periods_out.append(
            {
                "period_days": float(period_days),
                "period_hours": t_hours,
                "p_analytic": p_analytic,
                "p_analytic_exact": p_exact,
                "p_median_ref": analytic["p_median_ref"],
                "p_mc": p_mc,
                "mc_se": mc_se,
                "abs_diff": abs(p_mc - p_exact),
                "missed_fraction_mc": 1.0 - p_mc,
                "expected_missed_per_year_analytic": expected_spills_per_year * (1.0 - p_analytic),
                "expected_missed_per_year_analytic_exact": expected_spills_per_year * (1.0 - p_exact),
                "expected_missed_per_year_mc": float(missed_per_run.mean()),
                "missed_per_year_mc_std": float(missed_per_run.std()),
            }
        )

    return {
        "assumptions": {
            "spill_process": "Poisson process",
            "lambda_per_month": cfg.lambda_per_month,
            "month_days": cfg.month_days,
            "year_days": cfg.year_days,
            "expected_spills_per_year": expected_spills_per_year,
            "duration_distribution": "LogNormal(mu=ln(median_hours), sigma)",
            "median_duration_hours": cfg.median_hours,
            "sigma": cfg.sigma,
            "expected_duration_hours": expected_duration_hours,
            "sampling_model": "Instantaneous grab sample every T days with random phase ~ Uniform(0, T)",
            "n_runs": cfg.n_runs,
            "total_simulated_spills": total_spills,
            "seed": cfg.seed,
            "post_delay_s": cfg.post_delay_s,
            "post_delay_note": (
                "Задержка поста (60.0 с) взята из replay-теста сервиса как ориентир; "
                "позже будет заменена измеренной в полевых условиях."
            ),
        },
        "continuous_post": {
            "post_delay_s": cfg.post_delay_s,
            "post_delay_hours": post_delay_h,
            "p_detect_analytic": p_cont_analytic,
            "p_detect_mc": p_cont_mc,
            "expected_missed_per_year_analytic": expected_spills_per_year * (1.0 - p_cont_analytic),
            "expected_missed_per_year_mc": expected_spills_per_year * (1.0 - p_cont_mc),
        },
        "periods": periods_out,
    }


def plot_sampling_comparison(result: dict[str, Any], out_path: Path | str) -> Path:
    """Строит сравнительный график: плановый отбор (7/10/30 дн.) vs непрерывный пост."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    periods = result["periods"]
    cont = result["continuous_post"]
    assumptions = result["assumptions"]

    labels = [f"Раз в {int(p['period_days'])} дн." for p in periods] + [
        f"Пост 24/7\n({int(cont['post_delay_s'])} с)"
    ]
    detect_pct = [p["p_mc"] * 100.0 for p in periods] + [cont["p_detect_mc"] * 100.0]
    detect_analytic_pct = [p["p_analytic"] * 100.0 for p in periods] + [
        cont["p_detect_analytic"] * 100.0
    ]
    missed_year = [p["expected_missed_per_year_mc"] for p in periods] + [
        cont["expected_missed_per_year_mc"]
    ]

    x = np.arange(len(labels))
    colors = ["#b23a48", "#c95b42", "#d9823b", "#1b8a5a"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8), dpi=150)

    # Левый график: вероятность обнаружения сброса (%)
    bars1 = ax1.bar(x, detect_pct, color=colors, width=0.58, zorder=3, label="Монте-Карло")
    ax1.scatter(
        x[:-1],
        detect_analytic_pct[:-1],
        color="#111111",
        marker="D",
        s=36,
        zorder=4,
        label="Аналитика E[d]/T",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Вероятность обнаружения сброса, %")
    ax1.set_ylim(0, 115)
    ax1.set_title("Попадание пробы в сброс (%)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)
    for bar, val in zip(bars1, detect_pct):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.8,
            f"{val:.2f}%" if val < 10 else f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Правый график: ожидаемые пропущенные сбросы в год
    bars2 = ax2.bar(x, missed_year, color=colors, width=0.58, zorder=3)
    ax2.axhline(
        assumptions["expected_spills_per_year"],
        color="#555555",
        linestyle=":",
        linewidth=1.2,
        label=f"Всего сбросов/год = {assumptions['expected_spills_per_year']:.0f}",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Пропущенных сбросов в год")
    ax2.set_ylim(0, assumptions["expected_spills_per_year"] * 1.25)
    ax2.set_title("Ожидаемое число пропущенных сбросов в год")
    ax2.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    for bar, val in zip(bars2, missed_year):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.5,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    n_runs_fmt = f"{assumptions['n_runs']:,}".replace(",", " ")
    fig.suptitle(
        "Минуты вместо недель: плановый отбор проб vs непрерывный пост мониторинга\n"
        f"(λ = {assumptions['lambda_per_month']:.1f}/мес, медиана длительности = "
        f"{assumptions['median_duration_hours']:.1f} ч, σ = {assumptions['sigma']:.1f}, "
        f"N = {n_runs_fmt} прогонов)",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def run_sampling_analysis(
    json_out: Path | str,
    png_out: Path | str,
    cfg: SamplingConfig | None = None,
) -> dict[str, Any]:
    """Запускает симуляцию и сохраняет JSON + PNG."""
    result = simulate_sampling(cfg)
    json_path = Path(json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_sampling_comparison(result, png_out)
    return result
