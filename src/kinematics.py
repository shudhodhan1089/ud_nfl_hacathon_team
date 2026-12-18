"""Deterministic Combine tracking kinematics, QC segmentation, and phase features.

Pure functions operating on Combine frame sequences ONLY (zero NFL outcome dependencies).
Units: coordinates in yards (yd), speed in yd/s, time in seconds (s), heading in degrees [0, 360).
Smoothing policy (v1.0.0): offline zero-phase Savitzky-Golay filter (window=0.5s / 5 frames,
polyorder=2, mode='interp') on contiguous segments >=5 frames; raw sensitivity computed alongside.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import savgol_filter

FEATURE_VERSION = "1.0.0"
NOMINAL_DT_S = 0.1
GAP_FACTOR = 1.5
GAP_THRESHOLD_S = NOMINAL_DT_S * GAP_FACTOR  # 0.15 s
MIN_SEGMENT_FRAMES = 10  # 10 frames = 0.9 s elapsed at 10 Hz (9 intervals)
STATIONARY_SPEED_FLOOR_YD_S = 0.5
START_SPEED_THRESHOLD_YD_S = 1.0
PRE_TURN_MIN_SPEED_YD_S = 2.0
TURN_RATE_THRESHOLD_DEG_S = 30.0
TURN_MIN_TOTAL_DEG = 30.0
BRAKE_ACCEL_THRESHOLD_YD_S2 = -0.5


@dataclass(frozen=True)
class PreparedAttempt:
    """Validated, sorted, gap-segmented attempt frames."""

    qc_flag: str  # "PASS", "SEGMENTED_GAP", "QUARANTINED"
    rejection_reason: str | None
    n_raw_frames: int
    n_exact_dup_collapsed: int
    n_gaps: int
    input_out_of_order: bool
    segments: list[dict[str, np.ndarray]]


def circular_diff_deg(theta_deg: np.ndarray) -> np.ndarray:
    """Compute signed shortest angular difference in (-180, 180] degrees."""
    if len(theta_deg) < 2:
        return np.empty(0, dtype=np.float64)
    return ((theta_deg[1:] - theta_deg[:-1] + 180.0) % 360.0) - 180.0


def prepare_attempt_frames(
    times_s: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    s: np.ndarray,
    dir_deg: np.ndarray,
    gap_threshold_s: float = GAP_THRESHOLD_S,
) -> PreparedAttempt:
    """Sort frames stably by time, resolve duplicates/conflicts, and split at time gaps."""
    n_raw = len(times_s)
    if n_raw == 0:
        return PreparedAttempt("QUARANTINED", "MISSING_SOURCE", 0, 0, 0, False, [])

    t_arr = np.asarray(times_s, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    d_arr = np.asarray(dir_deg, dtype=np.float64)

    finite_mask = np.isfinite(t_arr) & np.isfinite(x_arr) & np.isfinite(y_arr) & np.isfinite(s_arr) & np.isfinite(d_arr)
    if not np.all(finite_mask):
        # Drop non-finite frames cleanly only if contiguous segments remain; record as gap-split
        t_arr = t_arr[finite_mask]
        x_arr = x_arr[finite_mask]
        y_arr = y_arr[finite_mask]
        s_arr = s_arr[finite_mask]
        d_arr = d_arr[finite_mask]
        if len(t_arr) == 0:
            return PreparedAttempt("QUARANTINED", "NON_FINITE_FRAMES", n_raw, 0, 0, False, [])

    order = np.argsort(t_arr, kind="mergesort")
    out_of_order = bool(not np.array_equal(order, np.arange(len(t_arr))))

    t_s = t_arr[order]
    x_s = x_arr[order]
    y_s = y_arr[order]
    s_s = s_arr[order]
    d_s = d_arr[order]

    # Resolve duplicate timestamps: collapse exact duplicates; quarantine conflicting ones
    keep_indices: list[int] = [0]
    n_dup_collapsed = 0
    for i in range(1, len(t_s)):
        if abs(t_s[i] - t_s[keep_indices[-1]]) <= 1e-9:
            prev = keep_indices[-1]
            same_vals = (
                abs(x_s[i] - x_s[prev]) <= 1e-6
                and abs(y_s[i] - y_s[prev]) <= 1e-6
                and abs(s_s[i] - s_s[prev]) <= 1e-6
                and abs(((d_s[i] - d_s[prev] + 180.0) % 360.0) - 180.0) <= 1e-4
            )
            if not same_vals:
                return PreparedAttempt(
                    qc_flag="QUARANTINED",
                    rejection_reason="DUPLICATE_CONFLICT",
                    n_raw_frames=n_raw,
                    n_exact_dup_collapsed=n_dup_collapsed,
                    n_gaps=0,
                    input_out_of_order=out_of_order,
                    segments=[],
                )
            n_dup_collapsed += 1
        else:
            keep_indices.append(i)

    idx = np.asarray(keep_indices, dtype=np.int64)
    t_u = t_s[idx]
    x_u = x_s[idx]
    y_u = y_s[idx]
    s_u = s_s[idx]
    d_u = d_s[idx]

    if len(t_u) < 2:
        return PreparedAttempt("QUARANTINED", "TOO_SHORT", n_raw, n_dup_collapsed, 0, out_of_order, [])

    dt = np.diff(t_u)
    gap_breaks = np.flatnonzero(dt > gap_threshold_s)
    n_gaps = int(len(gap_breaks))

    split_points = [0] + [int(g + 1) for g in gap_breaks] + [len(t_u)]
    segments: list[dict[str, np.ndarray]] = []
    for a, b in zip(split_points[:-1], split_points[1:]):
        if b - a >= 2:
            segments.append(
                {
                    "t": t_u[a:b],
                    "x": x_u[a:b],
                    "y": y_u[a:b],
                    "s": s_u[a:b],
                    "dir": d_u[a:b],
                }
            )

    qc_flag = "SEGMENTED_GAP" if n_gaps > 0 else "PASS"
    return PreparedAttempt(
        qc_flag=qc_flag,
        rejection_reason=None,
        n_raw_frames=n_raw,
        n_exact_dup_collapsed=n_dup_collapsed,
        n_gaps=n_gaps,
        input_out_of_order=out_of_order,
        segments=segments,
    )


def smooth_speed_and_accel(
    t: np.ndarray,
    s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smoothed speed (0.5s Savitzky-Golay) and signed tangential accelerations."""
    if len(s) >= 5:
        s_smooth = savgol_filter(s, window_length=5, polyorder=2, mode="interp")
        s_smooth = np.maximum(s_smooth, 0.0)
    else:
        s_smooth = s.copy()
    a_raw = np.gradient(s, t)
    a_smooth = np.gradient(s_smooth, t)
    return s_smooth, a_smooth, a_raw


def extract_attempt_kinematics(
    times_s: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    s: np.ndarray,
    dir_deg: np.ndarray,
    min_segment_frames: int = MIN_SEGMENT_FRAMES,
) -> dict[str, Any]:
    """Extract deterministic kinematics & phase features for one attempt."""
    prep = prepare_attempt_frames(times_s, x, y, s, dir_deg)
    base_meta = {
        "feature_version": FEATURE_VERSION,
        "qc_flag": prep.qc_flag,
        "n_raw_frames": prep.n_raw_frames,
        "n_exact_dup_collapsed": prep.n_exact_dup_collapsed,
        "n_gaps": prep.n_gaps,
        "input_out_of_order": prep.input_out_of_order,
    }

    def _empty_result(reason: str, qc_override: str | None = None) -> dict[str, Any]:
        return {
            **base_meta,
            "qc_flag": qc_override or prep.qc_flag,
            "valid_attempt": False,
            "attempt_reason": reason,
            "duration_s": None,
            "n_valid_frames": 0,
            "path_length_yd": None,
            "net_displacement_yd": None,
            "path_efficiency": None,
            "peak_speed_yd_s": None,
            "raw_peak_speed_yd_s": None,
            "p90_speed_yd_s": None,
            "burst_accel_p80_yd_s2": None,
            "raw_burst_accel_p80_yd_s2": None,
            "burst_reason": reason,
            "decel_mag_median_yd_s2": None,
            "decel_reason": reason,
            "total_active_turn_deg": None,
            "signed_net_turn_deg": None,
            "turn_duration_s": None,
            "speed_retention_ratio": None,
            "turn_reason": reason,
            "reaccel_1s_delta_yd_s": None,
            "time_to_recover_80pct_s": None,
            "reaccel_reason": reason,
        }

    if prep.qc_flag == "QUARANTINED" or not prep.segments:
        return _empty_result(prep.rejection_reason or "TOO_SHORT", qc_override="QUARANTINED")

    # Select longest contiguous valid segment (never bridge gaps)
    seg = max(prep.segments, key=lambda item: len(item["t"]))
    t = seg["t"]
    xv = seg["x"]
    yv = seg["y"]
    sv = seg["s"]
    dv = seg["dir"]

    if len(t) < min_segment_frames:
        return _empty_result("TOO_SHORT", qc_override="QUARANTINED")

    duration_s = float(t[-1] - t[0])
    step_disp = np.hypot(np.diff(xv), np.diff(yv))
    path_length = float(np.sum(step_disp))
    net_disp = float(np.hypot(xv[-1] - xv[0], yv[-1] - yv[0]))
    path_efficiency = (net_disp / path_length) if path_length > 1e-6 else None

    s_smooth, a_smooth, a_raw = smooth_speed_and_accel(t, sv)
    peak_speed = float(np.max(s_smooth))
    raw_peak_speed = float(np.max(sv))
    p90_speed = float(np.quantile(s_smooth, 0.90))

    # Active start check
    active_starts = np.flatnonzero(s_smooth >= START_SPEED_THRESHOLD_YD_S)
    if len(active_starts) == 0:
        return {
            **base_meta,
            "valid_attempt": False,
            "attempt_reason": "STATIONARY_OR_NO_START",
            "duration_s": duration_s,
            "n_valid_frames": int(len(t)),
            "path_length_yd": path_length,
            "net_displacement_yd": net_disp,
            "path_efficiency": path_efficiency,
            "peak_speed_yd_s": peak_speed,
            "raw_peak_speed_yd_s": raw_peak_speed,
            "p90_speed_yd_s": p90_speed,
            "burst_accel_p80_yd_s2": None,
            "raw_burst_accel_p80_yd_s2": None,
            "burst_reason": "STATIONARY_OR_NO_START",
            "decel_mag_median_yd_s2": None,
            "decel_reason": "STATIONARY_OR_NO_START",
            "total_active_turn_deg": 0.0,
            "signed_net_turn_deg": 0.0,
            "turn_duration_s": None,
            "speed_retention_ratio": None,
            "turn_reason": "STATIONARY_OR_NO_START",
            "reaccel_1s_delta_yd_s": None,
            "time_to_recover_80pct_s": None,
            "reaccel_reason": "STATIONARY_OR_NO_START",
        }

    start_idx = int(active_starts[0])
    peak_idx = start_idx + int(np.argmax(s_smooth[start_idx:]))

    # 1. Early burst acceleration: [t_start, min(t_start + 1.5s, t_peak)]
    burst_end_t = min(t[start_idx] + 1.5, t[peak_idx])
    burst_mask = (t >= t[start_idx]) & (t <= burst_end_t + 1e-9) & (a_smooth > 0.1)
    burst_raw_mask = (t >= t[start_idx]) & (t <= burst_end_t + 1e-9) & (a_raw > 0.1)
    if int(np.sum(burst_mask)) >= 3:
        burst_accel_p80 = float(np.quantile(a_smooth[burst_mask], 0.80))
        raw_burst_accel_p80 = float(np.quantile(a_raw[burst_raw_mask], 0.80)) if int(np.sum(burst_raw_mask)) >= 3 else None
        burst_reason = None
    else:
        burst_accel_p80 = None
        raw_burst_accel_p80 = None
        burst_reason = "INSUFFICIENT_PHASE"

    # 2. General deceleration magnitude (signed braking -a_smooth <= -0.5 after active >= 2.0)
    decel_mask = (np.arange(len(t)) >= start_idx) & (a_smooth <= BRAKE_ACCEL_THRESHOLD_YD_S2) & (s_smooth >= STATIONARY_SPEED_FLOOR_YD_S)
    if int(np.sum(decel_mask)) >= 3 and peak_speed >= PRE_TURN_MIN_SPEED_YD_S:
        decel_mag_median = float(np.median(-a_smooth[decel_mask]))
        decel_reason = None
    else:
        decel_mag_median = None
        decel_reason = "INSUFFICIENT_PHASE"

    # 3. Circular heading & turn detection (stationary floor >= 0.5 yd/s)
    dtheta = circular_diff_deg(dv)
    dt_arr = np.diff(t)
    active_step = np.minimum(s_smooth[1:], s_smooth[:-1]) >= STATIONARY_SPEED_FLOOR_YD_S
    total_active_turn_deg = float(np.sum(np.abs(dtheta[active_step]))) if np.any(active_step) else 0.0
    signed_net_turn_deg = float(np.sum(dtheta[active_step])) if np.any(active_step) else 0.0

    turn_rate = np.abs(dtheta) / dt_arr
    turn_step_idx = np.flatnonzero(active_step & (turn_rate >= TURN_RATE_THRESHOLD_DEG_S))

    best_deg = 0.0
    best_span: tuple[int, int] | None = None
    best_pre_speed = 0.0
    if len(turn_step_idx) > 0:
        cur_s = int(turn_step_idx[0])
        cur_e = int(turn_step_idx[0])
        clusters: list[tuple[int, int]] = []
        for k in turn_step_idx[1:]:
            ik = int(k)
            if ik - cur_e <= 3:
                cur_e = ik
            else:
                clusters.append((cur_s, cur_e + 1))
                cur_s = ik
                cur_e = ik
        clusters.append((cur_s, cur_e + 1))

        for cs, ce in clusters:
            pre_win_start = max(0, cs - 10)
            pre_speed = float(np.max(s_smooth[pre_win_start : cs + 1]))
            if pre_speed < PRE_TURN_MIN_SPEED_YD_S:
                continue
            post_win_end = min(len(s_smooth), ce + 15)
            post_speed = float(np.max(s_smooth[ce:post_win_end])) if ce < len(s_smooth) else 0.0
            rel_start = (t[cs] - t[0]) / duration_s if duration_s > 0 else 1.0
            # Exclude trailing post-finish deceleration turns at end of straight sprints
            if post_speed < PRE_TURN_MIN_SPEED_YD_S and rel_start > 0.85:
                continue
            ang = abs(float(np.sum(dtheta[cs:ce])))
            if ang >= TURN_MIN_TOTAL_DEG and ang > best_deg:
                best_deg = ang
                best_span = (cs, ce)
                best_pre_speed = pre_speed

    if best_span is None:
        turn_duration_s = None
        speed_retention_ratio = None
        turn_reason: str | None = "NO_TURN_EVENT"
        reaccel_1s_delta = None
        time_to_recover_80 = None
        reaccel_reason: str | None = "NO_TURN_EVENT"
    else:
        cs, ce = best_span
        turn_duration_s = float(t[ce] - t[cs])
        t_min_search_end = min(len(s_smooth), ce + 4)
        tmin_idx = cs + int(np.argmin(s_smooth[cs:t_min_search_end]))
        turn_min_speed = float(s_smooth[tmin_idx])
        speed_retention_ratio = float(turn_min_speed / best_pre_speed) if best_pre_speed > 0 else None
        turn_reason = None

        # Post-turn re-acceleration & 80% speed recovery
        target_80 = 0.80 * best_pre_speed
        post_t = t[tmin_idx:] - t[tmin_idx]
        post_s = s_smooth[tmin_idx:]
        if post_t[-1] >= 1.0 - 1e-9:
            idx_1s = int(np.argmin(np.abs(post_t - 1.0)))
            reaccel_1s_delta = float(post_s[idx_1s] - turn_min_speed)
        else:
            reaccel_1s_delta = None

        rec_hits = np.flatnonzero(post_s >= target_80)
        if len(rec_hits) > 0:
            time_to_recover_80 = float(post_t[int(rec_hits[0])])
            reaccel_reason = None if reaccel_1s_delta is not None else "PARTIAL_CENSORED_1S"
        else:
            time_to_recover_80 = None
            reaccel_reason = "CENSORED"

    return {
        **base_meta,
        "valid_attempt": True,
        "attempt_reason": None if prep.n_gaps == 0 else "SEGMENTED_GAP",
        "duration_s": duration_s,
        "n_valid_frames": int(len(t)),
        "path_length_yd": path_length,
        "net_displacement_yd": net_disp,
        "path_efficiency": path_efficiency,
        "peak_speed_yd_s": peak_speed,
        "raw_peak_speed_yd_s": raw_peak_speed,
        "p90_speed_yd_s": p90_speed,
        "burst_accel_p80_yd_s2": burst_accel_p80,
        "raw_burst_accel_p80_yd_s2": raw_burst_accel_p80,
        "burst_reason": burst_reason,
        "decel_mag_median_yd_s2": decel_mag_median,
        "decel_reason": decel_reason,
        "total_active_turn_deg": total_active_turn_deg,
        "signed_net_turn_deg": signed_net_turn_deg,
        "turn_duration_s": turn_duration_s,
        "speed_retention_ratio": speed_retention_ratio,
        "turn_reason": turn_reason,
        "reaccel_1s_delta_yd_s": reaccel_1s_delta,
        "time_to_recover_80pct_s": time_to_recover_80,
        "reaccel_reason": reaccel_reason,
    }
