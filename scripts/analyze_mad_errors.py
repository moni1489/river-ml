"""Detailed error analysis of the MAD detector on GECCO 2017, 2018, 2019.

Computes:
1. Dataset-level evaluation metrics (including both raw CLI `false_alarms_per_hour`
   and time-unit-corrected `false_alarms_per_hour_true`, since pandas 3.x uses
   datetime64[us, UTC] while `evaluate.py` divides `asi8` by 3.6e12).
2. Per-channel metrics (`ph`, `ec`, `turb`, `t_water`) both individually and via
   alarm-onset channel attribution in the 4-channel detector.
3. Detailed catalog of missed events (FN) and false alarms (FP) with timestamps,
   durations, channel deltas relative to pre-event baseline, and max MAD scores.
4. Summary tables (CSV) and diagnostic plots (PNG) in `exports/`.
"""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from riverml.datasets.load import CHANNELS, load_dataset
from riverml.detect.evaluate import noise_eps, score_events, segments
from riverml.detect.mad import MAD_TO_SIGMA, MadDetector, MadParams, run_detector
from riverml.schemas import EdgeState

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ROOT / "exports"
EXTERNAL = ROOT / "data" / "external"
CONFIG = ROOT / "configs" / "detector.yaml"
PARAMS_PATH = EXPORTS / "detector_params.json"
DATASETS = ("gecco2017", "gecco2018", "gecco2019")
TOL = 10


def load_base_params() -> MadParams:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    src = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    return MadParams(
        window=cfg["window"],
        k=float(src["k"]),
        consec=int(src["consec"]),
        min_channels=cfg["min_channels"],
        max_freeze=cfg["max_freeze"],
        eps=cfg["eps"],
    )


def true_hours_normal(label: np.ndarray, index: pd.DatetimeIndex, tol: int = TOL) -> float:
    events = segments(label)
    covered = np.zeros(len(label), dtype=bool)
    for s, e in events:
        covered[max(0, s - tol) : min(len(label) - 1, e + tol) + 1] = True
    normal = ~covered
    if not normal.any() or len(index) < 2:
        return float("nan")
    dt_s = float(np.median(np.diff(index.asi8)))
    # pandas 3.x uses microseconds for datetime64[us, UTC]; convert dynamically via unit
    unit = getattr(index.dtype, "unit", "ns")
    scale = {"s": 3600.0, "ms": 3.6e6, "us": 3.6e9, "ns": 3.6e12}[unit]
    return float(normal.sum()) * (dt_s / scale)


def run_stepwise(df: pd.DataFrame, channels: tuple[str, ...], params: MadParams) -> dict:
    """Run MadDetector step-by-step to capture scores, flags, and states."""
    det = MadDetector(params, channels)
    n = len(df)
    vals = df[list(channels)].to_numpy(dtype=float)
    states = np.zeros(n, dtype=np.int8)
    scores = {ch: np.full(n, np.nan, dtype=float) for ch in channels}
    flags_mat = {ch: np.zeros(n, dtype=bool) for ch in channels}
    code = {EdgeState.NORMAL: 0, EdgeState.SUSPECT: 1, EdgeState.ALARM: 2}
    for i, row in enumerate(vals):
        sample = dict(zip(channels, row.tolist()))
        step = det.update(sample)
        states[i] = code[step.state]
        for ch, sc in step.scores.items():
            scores[ch][i] = sc
        for ch in step.flags:
            flags_mat[ch][i] = True
    return {"states": states, "alarm": states == 2, "scores": scores, "flags": flags_mat}


def describe_window(
    df: pd.DataFrame,
    channels: tuple[str, ...],
    scores: dict[str, np.ndarray],
    s: int,
    e: int,
    pre_win: int = 30,
) -> dict:
    pre_lo = max(0, s - pre_win)
    pre_df = df.iloc[pre_lo:s] if s > pre_lo else df.iloc[s : min(len(df), e + 1)]
    seg_df = df.iloc[s : e + 1]
    out: dict[str, float | str | int] = {
        "start_idx": int(s),
        "end_idx": int(e),
        "start_ts": str(df.index[s]),
        "end_ts": str(df.index[e]),
        "duration_samples": int(e - s + 1),
        "duration_min": float((df.index[e] - df.index[s]).total_seconds() / 60.0),
    }
    for ch in channels:
        base = float(pre_df[ch].median()) if pre_df[ch].notna().any() else float("nan")
        diff = seg_df[ch] - base
        abs_diff = diff.abs()
        if abs_diff.notna().any():
            pk_pos = abs_diff.idxmax()
            signed_delta = float(diff.loc[pk_pos])
            max_abs_delta = float(abs_diff.loc[pk_pos])
        else:
            signed_delta = float("nan")
            max_abs_delta = float("nan")
        sc_slice = scores[ch][s : e + 1]
        valid_sc = sc_slice[~np.isnan(sc_slice)]
        max_sc = float(np.max(valid_sc)) if valid_sc.size else 0.0
        out[f"{ch}_base"] = base
        out[f"{ch}_delta_signed"] = signed_delta
        out[f"{ch}_delta_abs"] = max_abs_delta
        out[f"{ch}_max_score"] = max_sc
    return out


def analyze() -> None:
    EXPORTS.mkdir(parents=True, exist_ok=True)
    base_params = load_base_params()

    eval_rows = []
    ch_rows = []
    fn_rows = []
    fp_rows = []
    cached = {}

    for name in DATASETS:
        df = load_dataset(name, EXTERNAL)
        channels = tuple(c for c in CHANNELS if df[c].notna().mean() > 0.5)
        est = noise_eps(df, channels)
        channels = tuple(c for c in channels if c in est)
        p = replace(base_params, eps={**base_params.eps, **est})
        label = df["label"].to_numpy(dtype=bool)

        trace = run_stepwise(df, channels, p)
        alarm = trace["alarm"]
        m = score_events(alarm, label, df.index, tol=TOL)
        hrs_true = true_hours_normal(label, df.index, tol=TOL)
        fa_true = m.false_alarms / hrs_true if hrs_true else float("nan")

        eval_rows.append(
            {
                "dataset": name,
                "n_samples": len(df),
                "channels": ",".join(channels),
                "true_hours_normal": round(hrs_true, 2),
                **asdict(m),
                "false_alarms_per_hour_true": fa_true,
                "eps_json": json.dumps({k: float(v) for k, v in est.items()}),
            }
        )

        # Event-level FN and FP extraction
        events = segments(label)
        onsets = np.flatnonzero(np.diff(np.concatenate([[0], alarm.astype(np.int8)])) == 1)
        alarm_segs = segments(alarm)
        covered = np.zeros(len(label), dtype=bool)
        for idx_ev, (s, e) in enumerate(events):
            lo, hi = max(0, s - TOL), min(len(label) - 1, e + TOL)
            covered[lo : hi + 1] = True
            hits = np.flatnonzero(alarm[s : hi + 1])
            if hits.size == 0:
                info = describe_window(df, channels, trace["scores"], s, e)
                # Also check max score including +/- TOL window
                info["dataset"] = name
                info["event_num"] = idx_ev + 1
                fn_rows.append(info)

        for seg_s, seg_e in alarm_segs:
            if not covered[seg_s]:
                info = describe_window(df, channels, trace["scores"], seg_s, seg_e)
                trig_chs = [ch for ch in channels if trace["flags"][ch][seg_s]]
                info["dataset"] = name
                info["trigger_channels"] = ",".join(trig_chs)
                fp_rows.append(info)

        # Per-channel evaluation (running detector on each channel independently)
        # Plus attribution on full detector
        true_onset_mask = covered[onsets] if onsets.size else np.array([], dtype=bool)
        for ch in channels:
            vals_ch = df[[ch]].to_numpy(dtype=float)
            alarm_ch = run_detector(vals_ch, (ch,), p) == 2
            mc = score_events(alarm_ch, label, df.index, tol=TOL)
            fa_ch_true = mc.false_alarms / hrs_true if hrs_true else float("nan")

            tp_attrib = int(sum(trace["flags"][ch][i] for i in onsets[true_onset_mask])) if onsets.size else 0
            fp_attrib = int(sum(trace["flags"][ch][i] for i in onsets[~true_onset_mask])) if onsets.size else 0

            ch_rows.append(
                {
                    "dataset": name,
                    "channel": ch,
                    "eps": float(p.eps[ch]),
                    "n_events": mc.n_events,
                    "detected": mc.detected,
                    "recall": mc.recall,
                    "precision": mc.precision,
                    "false_alarms": mc.false_alarms,
                    "fa_per_hour_raw": mc.false_alarms_per_hour,
                    "fa_per_hour_true": fa_ch_true,
                    "median_latency_samples": mc.median_latency_samples,
                    "p90_latency_samples": mc.p90_latency_samples,
                    "full_det_tp_onsets_flagged": tp_attrib,
                    "full_det_fp_onsets_flagged": fp_attrib,
                }
            )

        cached[name] = (df, channels, p, trace)

    eval_df = pd.DataFrame(eval_rows)
    ch_df = pd.DataFrame(ch_rows)
    fn_df = pd.DataFrame(fn_rows)
    fp_df = pd.DataFrame(fp_rows)

    eval_df.to_csv(EXPORTS / "evaluate_summary.csv", index=False)
    ch_df.to_csv(EXPORTS / "channel_metrics.csv", index=False)
    fn_df.to_csv(EXPORTS / "fn_events.csv", index=False)
    fp_df.to_csv(EXPORTS / "fp_events.csv", index=False)

    # Plot 1: Per-channel recall & false alarms across datasets
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    chs = list(CHANNELS)
    x = np.arange(len(chs))
    width = 0.25
    for idx, name in enumerate(DATASETS):
        sub = ch_df[ch_df["dataset"] == name].set_index("channel").reindex(chs)
        axes[0].bar(x + (idx - 1) * width, sub["recall"], width, label=name)
        axes[1].bar(x + (idx - 1) * width, sub["false_alarms"], width, label=name)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(chs)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Event Recall")
    axes[0].set_title("Single-Channel Event Recall (k=6.0, consec=5)")
    axes[0].axhline(0.6, color="red", linestyle="--", linewidth=1, label="recall=0.6")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(chs)
    axes[1].set_ylabel("False Alarms (count)")
    axes[1].set_title("Single-Channel False Alarms (count)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(EXPORTS / "error_analysis_channels.png", dpi=150)
    plt.close(fig)

    # Select 3 representative non-NaN FN (one per dataset)
    # and 3 representative FP (one per dataset)
    fn_picks = []
    for ds in ("gecco2017", "gecco2018", "gecco2019"):
        sub = fn_df[(fn_df["dataset"] == ds) & (fn_df["ph_base"].notna())]
        if not sub.empty:
            # pick one with strongest max_score across channels to inspect borderline/sub-threshold misses,
            # or median duration
            score_cols = [f"{c}_max_score" for c in ("ph", "ec", "t_water", "turb") if f"{c}_max_score" in sub.columns]
            sub = sub.copy()
            sub["best_score"] = sub[score_cols].max(axis=1)
            sub_sorted = sub.sort_values("best_score", ascending=False)
            pick = sub_sorted.iloc[min(len(sub_sorted) // 2, len(sub_sorted) - 1)]
            fn_picks.append(pick)
    if len(fn_picks) < 3:
        for _, r in fn_df[fn_df["ph_base"].notna()].iterrows():
            if len(fn_picks) >= 3:
                break
            fn_picks.append(r)

    fp_picks = []
    for ds in ("gecco2017", "gecco2018", "gecco2019"):
        sub = fp_df[fp_df["dataset"] == ds]
        if not sub.empty:
            pick = sub.sort_values("duration_samples", ascending=False).iloc[0]
            fp_picks.append(pick)

    # Plot 2: 3 FN and 3 FP detailed trajectories
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    for row_i in range(3):
        for col_i, (kind, picks) in enumerate([("FN (Missed Event)", fn_picks), ("FP (False Alarm)", fp_picks)]):
            ax = axes[row_i, col_i]
            if row_i >= len(picks):
                ax.axis("off")
                continue
            r = picks[row_i]
            ds = r["dataset"]
            df, channels, p, trace = cached[ds]
            s, e = int(r["start_idx"]), int(r["end_idx"])
            lo = max(0, s - 40)
            hi = min(len(df) - 1, e + 40)
            rel_t = np.arange(lo, hi + 1) - s
            for ch in channels:
                sc = trace["scores"][ch][lo : hi + 1]
                ax.plot(rel_t, sc, label=ch, linewidth=1.2)
            ax.axhline(p.k, color="black", linestyle="--", linewidth=1, label=f"k={p.k}")
            ax.axvspan(0, e - s, color="red" if col_i == 0 else "orange", alpha=0.18,
                       label="GT event" if col_i == 0 else "Alarm")
            ax.set_title(
                f"{kind} | {ds} | {r['start_ts'][:16]} | dur={int(r['duration_samples'])}m",
                fontsize=9,
            )
            ax.set_xlabel("Samples relative to start (1 min/sample)")
            ax.set_ylabel("MAD score")
            ax.grid(alpha=0.3)
            if row_i == 0:
                ax.legend(fontsize=7, ncol=3, loc="upper right")

    fig.tight_layout()
    fig.savefig(EXPORTS / "fn_fp_examples.png", dpi=150)
    plt.close(fig)

    # Print concise summary for inspection
    print("=== EVALUATE SUMMARY ===")
    print(eval_df[["dataset", "n_events", "detected", "recall", "precision", "false_alarms",
                   "false_alarms_per_hour", "false_alarms_per_hour_true", "median_latency_samples",
                   "p90_latency_samples"]].to_string(index=False))
    print("\n=== CHANNEL METRICS ===")
    print(ch_df[["dataset", "channel", "eps", "detected", "recall", "precision",
                 "false_alarms", "fa_per_hour_true", "full_det_tp_onsets_flagged",
                 "full_det_fp_onsets_flagged"]].to_string(index=False))
    print("\n=== FN BREAKDOWN ===")
    score_cols = [f"{c}_max_score" for c in CHANNELS]
    fn_df["best_score"] = fn_df[score_cols].max(axis=1)
    for ds, g in fn_df.groupby("dataset"):
        n_nan = int(g["ph_base"].isna().sum())
        n_sub_k = int(((g["ph_base"].notna()) & (g["best_score"] <= base_params.k)).sum())
        n_over_k = int(((g["ph_base"].notna()) & (g["best_score"] > base_params.k)).sum())
        print(f"  {ds}: total_FN={len(g)}, all_NaN={n_nan}, max_score<=k({base_params.k})={n_sub_k}, max_score>k_brief={n_over_k}")

    print("\n=== FP BREAKDOWN ===")
    for ds, g in fp_df.groupby("dataset"):
        n_freeze = int((g["duration_samples"] >= 590).sum())
        n_short = int((g["duration_samples"] <= 5).sum())
        by_trig = g["trigger_channels"].value_counts().to_dict()
        print(f"  {ds}: total_FP={len(g)}, freeze_lock(>=590m)={n_freeze}, short(<=5m)={n_short}, triggers={by_trig}")

    print("\n=== SELECTED 3 FN ===")
    print(pd.DataFrame(fn_picks).to_string(index=False))
    print("\n=== SELECTED 3 FP ===")
    print(pd.DataFrame(fp_picks).to_string(index=False))


if __name__ == "__main__":
    analyze()
