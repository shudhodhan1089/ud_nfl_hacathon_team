"""Phase 4 Movement Physics Sensitivity, Repeatability, Cohort Drift & Outlier Audit.

Operates strictly on Combine inputs (zero NFL outcome data). Outputs:
- artifacts/summaries/physics_sensitivity_audit.json
- Anonymized QA plots for all rejected/failed attempts in artifacts/qa_plots/
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

from execution.extract_combine_features import _save_anonymized_qa_plot, canonicalize_drill
from execution.inventory import NULL_VALUES, PARSE_OPTS
from src.kinematics import (
    BRAKE_ACCEL_THRESHOLD_YD_S2,
    MIN_SEGMENT_FRAMES,
    PRE_TURN_MIN_SPEED_YD_S,
    START_SPEED_THRESHOLD_YD_S,
    STATIONARY_SPEED_FLOOR_YD_S,
    TURN_MIN_TOTAL_DEG,
    circular_diff_deg,
    extract_attempt_kinematics,
    prepare_attempt_frames,
)


def _extract_param_variant(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    s: np.ndarray,
    dir_deg: np.ndarray,
    sg_window: int | None,
    turn_rate_thresh: float = 30.0,
    brake_thresh: float = BRAKE_ACCEL_THRESHOLD_YD_S2,
) -> dict[str, float | None]:
    """Run parameterized kinematics on a clean attempt for sensitivity testing."""
    prep = prepare_attempt_frames(t, x, y, s, dir_deg)
    if prep.qc_flag == "QUARANTINED" or not prep.segments:
        return {}
    seg = max(prep.segments, key=lambda item: len(item["t"]))
    tv, sv, dv = seg["t"], seg["s"], seg["dir"]
    if len(tv) < MIN_SEGMENT_FRAMES:
        return {}

    if sg_window is not None and len(sv) >= sg_window:
        s_sm = np.maximum(savgol_filter(sv, window_length=sg_window, polyorder=2, mode="interp"), 0.0)
    else:
        s_sm = sv.copy()
    a_sm = np.gradient(s_sm, tv)

    starts = np.flatnonzero(s_sm >= START_SPEED_THRESHOLD_YD_S)
    if len(starts) == 0:
        return {}
    start_idx = int(starts[0])
    peak_idx = start_idx + int(np.argmax(s_sm[start_idx:]))
    peak_speed = float(np.max(s_sm))

    burst_end = min(tv[start_idx] + 1.5, tv[peak_idx])
    b_mask = (tv >= tv[start_idx]) & (tv <= burst_end + 1e-9) & (a_sm > 0.1)
    burst = float(np.quantile(a_sm[b_mask], 0.80)) if int(np.sum(b_mask)) >= 3 else None

    d_mask = (np.arange(len(tv)) >= start_idx) & (a_sm <= brake_thresh) & (s_sm >= STATIONARY_SPEED_FLOOR_YD_S)
    decel = float(np.median(-a_sm[d_mask])) if (int(np.sum(d_mask)) >= 3 and peak_speed >= PRE_TURN_MIN_SPEED_YD_S) else None

    dtheta = circular_diff_deg(dv)
    dt_arr = np.diff(tv)
    act = np.minimum(s_sm[1:], s_sm[:-1]) >= STATIONARY_SPEED_FLOOR_YD_S
    t_idx = np.flatnonzero(act & ((np.abs(dtheta) / dt_arr) >= turn_rate_thresh))

    dur_s = float(tv[-1] - tv[0])
    best_deg = 0.0
    best_span = None
    best_pre = 0.0
    if len(t_idx) > 0:
        cs, ce = int(t_idx[0]), int(t_idx[0])
        clusters = []
        for k in t_idx[1:]:
            ik = int(k)
            if ik - ce <= 3:
                ce = ik
            else:
                clusters.append((cs, ce + 1))
                cs = ce = ik
        clusters.append((cs, ce + 1))
        for c0, c1 in clusters:
            pre = float(np.max(s_sm[max(0, c0 - 10) : c0 + 1]))
            if pre < PRE_TURN_MIN_SPEED_YD_S:
                continue
            post = float(np.max(s_sm[c1 : min(len(s_sm), c1 + 15)])) if c1 < len(s_sm) else 0.0
            if post < PRE_TURN_MIN_SPEED_YD_S and ((tv[c0] - tv[0]) / dur_s > 0.85):
                continue
            ang = abs(float(np.sum(dtheta[c0:c1])))
            if ang >= TURN_MIN_TOTAL_DEG and ang > best_deg:
                best_deg = ang
                best_span = (c0, c1)
                best_pre = pre

    turn_dur = None
    ret = None
    recov = None
    reaccel = None
    if best_span is not None:
        c0, c1 = best_span
        turn_dur = float(tv[c1] - tv[c0])
        tmin = c0 + int(np.argmin(s_sm[c0 : min(len(s_sm), c1 + 4)]))
        tmin_s = float(s_sm[tmin])
        ret = float(tmin_s / best_pre) if best_pre > 0 else None
        post_t = tv[tmin:] - tv[tmin]
        post_s = s_sm[tmin:]
        if post_t[-1] >= 1.0 - 1e-9:
            reaccel = float(post_s[int(np.argmin(np.abs(post_t - 1.0)))] - tmin_s)
        hits = np.flatnonzero(post_s >= 0.80 * best_pre)
        if len(hits) > 0:
            recov = float(post_t[int(hits[0])])

    return {
        "peak_speed_yd_s": peak_speed,
        "burst_accel_p80_yd_s2": burst,
        "decel_mag_median_yd_s2": decel,
        "turn_duration_s": turn_dur,
        "speed_retention_ratio": ret,
        "reaccel_1s_delta_yd_s": reaccel,
        "time_to_recover_80pct_s": recov,
    }


def _pair_corr(a_vals: list[float | None], b_vals: list[float | None]) -> dict[str, Any]:
    pairs = [(a, b) for a, b in zip(a_vals, b_vals) if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
    if len(pairs) < 5:
        return {"n_pairs": len(pairs), "spearman_rho": None, "median_abs_diff": None, "p95_abs_diff": None}
    arr_a = np.array([p[0] for p in pairs])
    arr_b = np.array([p[1] for p in pairs])
    diff = np.abs(arr_a - arr_b)
    rho = float(spearmanr(arr_a, arr_b).statistic) if np.std(arr_a) > 0 and np.std(arr_b) > 0 else None
    return {
        "n_pairs": len(pairs),
        "spearman_rho": rho,
        "median_abs_diff": float(np.median(diff)),
        "p95_abs_diff": float(np.quantile(diff, 0.95)),
    }


def run_physics_audit(raw_dir: Path, out_dir: Path, qa_plots_dir: Path | None) -> dict[str, Any]:
    """Run sensitivity, repeatability, cohort drift, outlier, and rejected-attempt audit."""
    conv_opts = pa_csv.ConvertOptions(strings_can_be_null=True, quoted_strings_can_be_null=True, null_values=NULL_VALUES)
    comb = pa_csv.read_csv(raw_dir / "combine_results.csv", convert_options=conv_opts)
    ct = pa_csv.read_csv(raw_dir / "combine_tracking.csv", parse_options=PARSE_OPTS, convert_options=conv_opts)
    cpos = {int(n): str(p) for n, p in zip(comb["nfl_id"].to_pylist(), comb["combine_position"].to_pylist()) if n is not None}

    ct_p = ct.filter(pc.equal(ct["entity_type"], "PLAYER"))
    keys = ["draft_year", "event_id", "nfl_id", "drill_type", "drill_name", "attempt"]
    tbl = ct_p.append_column("_t", pc.cast(ct_p["time"], pa.timestamp("ns")))
    order = pc.sort_indices(tbl, sort_keys=[(k, "ascending") for k in keys]).to_numpy(zero_copy_only=False)

    dy_arr = tbl["draft_year"].to_numpy(zero_copy_only=False)[order]
    nid_arr = tbl["nfl_id"].to_numpy(zero_copy_only=False)[order]
    dn_arr = tbl["drill_name"].to_numpy(zero_copy_only=False)[order]
    t_arr = tbl["_t"].to_numpy(zero_copy_only=False).view("int64")[order].astype(np.float64) / 1e9
    x_arr = tbl["x"].to_numpy(zero_copy_only=False).astype(np.float64)[order]
    y_arr = tbl["y"].to_numpy(zero_copy_only=False).astype(np.float64)[order]
    s_arr = tbl["s"].to_numpy(zero_copy_only=False).astype(np.float64)[order]
    d_arr = tbl["dir"].to_numpy(zero_copy_only=False).astype(np.float64)[order]

    boundary = np.zeros(len(t_arr), dtype=bool)
    boundary[0] = True
    for k in keys:
        v = tbl[k].to_numpy(zero_copy_only=False)[order]
        boundary[1:] |= (v[1:] != v[:-1])
    starts = np.flatnonzero(boundary)
    ends = np.append(starts[1:], len(t_arr))

    # Store per-attempt values for sensitivity, repeatability, cohort drift, outliers
    metrics = [
        "peak_speed_yd_s",
        "burst_accel_p80_yd_s2",
        "decel_mag_median_yd_s2",
        "turn_duration_s",
        "speed_retention_ratio",
        "reaccel_1s_delta_yd_s",
        "time_to_recover_80pct_s",
    ]
    base_vecs: dict[str, list[float | None]] = defaultdict(list)
    raw_vecs: dict[str, list[float | None]] = defaultdict(list)
    sg7_vecs: dict[str, list[float | None]] = defaultdict(list)
    tr20_vecs: dict[str, list[float | None]] = defaultdict(list)
    tr45_vecs: dict[str, list[float | None]] = defaultdict(list)
    br03_vecs: dict[str, list[float | None]] = defaultdict(list)
    br10_vecs: dict[str, list[float | None]] = defaultdict(list)

    repeat_buckets: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    cohort_buckets: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    outlier_vals: dict[str, list[float]] = defaultdict(list)
    zero_recov_count = 0
    recov_total_count = 0
    rejected_details: list[dict[str, Any]] = []
    gap_sens_counts = {"0.12": 0, "0.15": 0, "0.20": 0}
    strat_saved: set[tuple[str, str, int]] = set()
    strat_targets = {
        ("TE", "GAUNTLET_DRILL"),
        ("TE", "IN_ROUTE_LEFT"),
        ("DB", "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION"),
        ("DB", "BOX_DRILL"),
    }
    db45_boundary: dict[int, list[tuple[int, float, float, float, float, float]]] = defaultdict(list)

    rej_idx = 0
    for st, en in zip(starts, ends):
        pid = int(nid_arr[st])
        pos = cpos.get(pid, "UNK")
        dy = int(dy_arr[st])
        canon_dn, _ = canonicalize_drill(str(dn_arr[st]))
        tv, xv, yv, sv, dv = t_arr[st:en], x_arr[st:en], y_arr[st:en], s_arr[st:en], d_arr[st:en]

        dt_u = np.diff(np.sort(tv))
        if np.any(dt_u > 0.12):
            gap_sens_counts["0.12"] += 1
        if np.any(dt_u > 0.15):
            gap_sens_counts["0.15"] += 1
        if np.any(dt_u > 0.20):
            gap_sens_counts["0.20"] += 1

        feat = extract_attempt_kinematics(tv, xv, yv, sv, dv)
        if not feat["valid_attempt"]:
            rej_idx += 1
            rejected_details.append(
                {
                    "sample": rej_idx,
                    "combine_position": pos,
                    "draft_year": dy,
                    "canonical_drill_name": canon_dn,
                    "reason": feat["attempt_reason"],
                    "n_raw_frames": feat["n_raw_frames"],
                    "peak_speed_yd_s": feat["peak_speed_yd_s"],
                }
            )
            if qa_plots_dir is not None:
                _save_anonymized_qa_plot(
                    qa_plots_dir / f"REJECTED_{pos}_{canon_dn}_sample{rej_idx}.png",
                    f"REJECTED ({feat['attempt_reason']}) | {pos} | {canon_dn} | cohort={dy}",
                    tv,
                    sv,
                    dv,
                    feat,
                )
            continue

        if feat["time_to_recover_80pct_s"] is not None:
            recov_total_count += 1
            if feat["time_to_recover_80pct_s"] == 0.0:
                zero_recov_count += 1

        for m in metrics:
            v = feat.get(m)
            base_vecs[m].append(v)
            if v is not None and np.isfinite(v):
                outlier_vals[m].append(float(v))

        cohort_buckets[(pos, canon_dn, dy)].append(feat)
        if qa_plots_dir is not None and (pos, canon_dn) in strat_targets and (pos, canon_dn, dy) not in strat_saved:
            strat_saved.add((pos, canon_dn, dy))
            _save_anonymized_qa_plot(
                qa_plots_dir / f"STRAT_{pos}_{canon_dn}_{dy}.png",
                f"STRATIFIED | {pos} | {canon_dn} | cohort={dy}",
                tv,
                sv,
                dv,
                feat,
            )
        if pos == "DB" and canon_dn == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION":
            act = np.flatnonzero(sv >= 1.0)
            net_hdg = abs(((dv[act[-1]] - dv[act[0]] + 180.0) % 360.0) - 180.0) if len(act) >= 2 else 0.0
            db45_boundary[dy].append(
                (len(tv), float(tv[-1] - tv[0]), float(sv[0]), float(sv[-1]), float(np.max(sv)), float(net_hdg))
            )
        if pos in {"TE", "DB", "DL"}:
            repeat_buckets[(pos, canon_dn, pid)].append(feat)

        # Run parameter sensitivity variants (on TE/DB/DL attempts to keep runtime tight & focused)
        if pos in {"TE", "DB", "DL"}:
            v_raw = _extract_param_variant(tv, xv, yv, sv, dv, sg_window=None)
            v_sg7 = _extract_param_variant(tv, xv, yv, sv, dv, sg_window=7)
            v_tr20 = _extract_param_variant(tv, xv, yv, sv, dv, sg_window=5, turn_rate_thresh=20.0)
            v_tr45 = _extract_param_variant(tv, xv, yv, sv, dv, sg_window=5, turn_rate_thresh=45.0)
            v_br03 = _extract_param_variant(tv, xv, yv, sv, dv, sg_window=5, brake_thresh=-0.3)
            v_br10 = _extract_param_variant(tv, xv, yv, sv, dv, sg_window=5, brake_thresh=-1.0)
            for m in metrics:
                raw_vecs[f"sub_{m}"].append(feat.get(m))
                raw_vecs[m].append(v_raw.get(m))
                sg7_vecs[m].append(v_sg7.get(m))
                tr20_vecs[m].append(v_tr20.get(m))
                tr45_vecs[m].append(v_tr45.get(m))
                br03_vecs[m].append(v_br03.get(m))
                br10_vecs[m].append(v_br10.get(m))

    # 1. Smoothing & Threshold sensitivity
    sensitivity = {
        "sg5_vs_raw": {m: _pair_corr(raw_vecs[f"sub_{m}"], raw_vecs[m]) for m in metrics},
        "sg5_vs_sg7": {m: _pair_corr(raw_vecs[f"sub_{m}"], sg7_vecs[m]) for m in metrics},
        "turn_rate_30_vs_20": {
            m: _pair_corr(raw_vecs[f"sub_{m}"], tr20_vecs[m])
            for m in ["turn_duration_s", "speed_retention_ratio", "reaccel_1s_delta_yd_s", "time_to_recover_80pct_s"]
        },
        "turn_rate_30_vs_45": {
            m: _pair_corr(raw_vecs[f"sub_{m}"], tr45_vecs[m])
            for m in ["turn_duration_s", "speed_retention_ratio", "reaccel_1s_delta_yd_s", "time_to_recover_80pct_s"]
        },
        "brake_thresh_05_vs_03": {"decel_mag_median_yd_s2": _pair_corr(raw_vecs["sub_decel_mag_median_yd_s2"], br03_vecs["decel_mag_median_yd_s2"])},
        "brake_thresh_05_vs_10": {"decel_mag_median_yd_s2": _pair_corr(raw_vecs["sub_decel_mag_median_yd_s2"], br10_vecs["decel_mag_median_yd_s2"])},
        "gap_threshold_attempts_triggered": gap_sens_counts,
    }

    # 2. Within-player repeatability on repeated drills (>= 2 valid attempts)
    repeatability: dict[str, Any] = {}
    drill_pairs: dict[tuple[str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for (pos, dn, _pid), atts in repeat_buckets.items():
        if len(atts) >= 2:
            drill_pairs[(pos, dn)].append((atts[0], atts[1]))
    for (pos, dn), pairs in sorted(drill_pairs.items()):
        if len(pairs) < 10:
            continue
        rep_metrics = {}
        for m in ["peak_speed_yd_s", "burst_accel_p80_yd_s2", "decel_mag_median_yd_s2", "speed_retention_ratio", "time_to_recover_80pct_s"]:
            c = _pair_corr([p[0].get(m) for p in pairs], [p[1].get(m) for p in pairs])
            if c["n_pairs"] >= 10:
                rep_metrics[m] = c
        if rep_metrics:
            repeatability[f"{pos}|{dn}"] = {"n_players_with_2plus_attempts": len(pairs), "metrics": rep_metrics}

    # 3. Across-cohort consistency (2023 vs 2024 vs 2025 medians for key TE/DB drills)
    cohort_consistency: dict[str, Any] = {}
    for pos, dn in [
        ("TE", "GAUNTLET_DRILL"),
        ("TE", "IN_ROUTE_LEFT"),
        ("TE", "FLAT_ROUTE_LEFT"),
        ("TE", "FORTY_YARD_DASH"),
        ("DB", "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION"),
        ("DB", "BOX_DRILL"),
    ]:
        yr_map = {}
        for dy in (2023, 2024, 2025):
            atts = cohort_buckets.get((pos, dn, dy), [])
            if not atts:
                continue
            yr_map[str(dy)] = {
                "n_attempts": len(atts),
                "peak_speed_med": float(np.median([a["peak_speed_yd_s"] for a in atts if a["peak_speed_yd_s"] is not None])),
                "burst_med": float(np.median([a["burst_accel_p80_yd_s2"] for a in atts if a["burst_accel_p80_yd_s2"] is not None])) if any(a["burst_accel_p80_yd_s2"] is not None for a in atts) else None,
                "decel_med": float(np.median([a["decel_mag_median_yd_s2"] for a in atts if a["decel_mag_median_yd_s2"] is not None])) if any(a["decel_mag_median_yd_s2"] is not None for a in atts) else None,
                "ret_med": float(np.median([a["speed_retention_ratio"] for a in atts if a["speed_retention_ratio"] is not None])) if any(a["speed_retention_ratio"] is not None for a in atts) else None,
            }
        cohort_consistency[f"{pos}|{dn}"] = yr_map

    # 4. Outliers & 0.0s recovery floor audit
    distributions = {}
    for m, vals in outlier_vals.items():
        arr = np.array(vals)
        distributions[m] = {
            "n": len(arr),
            "min": float(np.min(arr)),
            "p01": float(np.quantile(arr, 0.01)),
            "p50": float(np.median(arr)),
            "p99": float(np.quantile(arr, 0.99)),
            "max": float(np.max(arr)),
        }

    db45_summary = {}
    for dy, rows in sorted(db45_boundary.items()):
        arr = np.array(rows, dtype=float)
        db45_summary[str(dy)] = {
            "n_attempts": len(arr),
            "frames_p10_p50_p90": [float(v) for v in np.quantile(arr[:, 0], [0.1, 0.5, 0.9])],
            "duration_s_p10_p50_p90": [float(v) for v in np.quantile(arr[:, 1], [0.1, 0.5, 0.9])],
            "s_start_med": float(np.median(arr[:, 2])),
            "s_end_med": float(np.median(arr[:, 3])),
            "s_peak_med": float(np.median(arr[:, 4])),
            "net_start_to_end_hdg_deg_p10_p50_p90": [float(v) for v in np.quantile(arr[:, 5], [0.1, 0.5, 0.9])],
        }

    payload = {
        "schema_version": "1.1.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rejected_attempts": rejected_details,
        "stratified_qa_plots_generated": [f"STRAT_{p}_{d}_{y}.png" for (p, d, y) in sorted(strat_saved)],
        "db_45_transition_boundary_investigation": db45_summary,
        "zero_recovery_time_audit": {
            "total_recovered_attempts": recov_total_count,
            "zero_second_recoveries_retention_ge_80pct": zero_recov_count,
            "fraction_zero": (zero_recov_count / recov_total_count) if recov_total_count else 0.0,
        },
        "sensitivity": sensitivity,
        "within_player_repeatability": repeatability,
        "across_cohort_consistency": cohort_consistency,
        "feature_distributions_all_valid_attempts": distributions,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "physics_sensitivity_audit.json"
    tmp_path = out_dir / ".physics_sensitivity_audit.json.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 physics sensitivity & repeatability audit.")
    parser.add_argument("--raw-dir", type=Path, default=Path("nfl-big-data-bowl-2027"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/summaries"))
    parser.add_argument("--qa-plots-dir", type=Path, default=Path("artifacts/qa_plots"))
    args = parser.parse_args()
    run_physics_audit(args.raw_dir, args.out_dir, args.qa_plots_dir)


if __name__ == "__main__":
    main()
