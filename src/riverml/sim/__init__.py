"""Симуляция планового отбора проб и сравнение с непрерывным постом."""
from riverml.sim.sampling import (
    SamplingConfig,
    analytic_hit_probability,
    lognormal_mean_hours,
    plot_sampling_comparison,
    run_sampling_analysis,
    simulate_sampling,
)

__all__ = [
    "SamplingConfig",
    "analytic_hit_probability",
    "lognormal_mean_hours",
    "plot_sampling_comparison",
    "run_sampling_analysis",
    "simulate_sampling",
]
