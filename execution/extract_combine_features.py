"""Deterministic Combine feature extraction (DATA-05) with zero NFL outcome imports.

Reads ONLY Combine inputs (`players.csv`, `combine_results.csv`, `combine_tracking.csv`).
Never imports or reads `player_play.csv`, `games.csv`, or `player_career_successes.csv`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq

from execution.inventory import NULL_VALUES, PARSE_OPTS, read_csv_header, sha256_file
from src.kinematics import (
    FEATURE_VERSION,
    extract_attempt_kinematics,
    smooth_speed_and_accel,
)

# Verified punctuation/article renames across 2023-2025 Combine cohorts only
DRILL_ALIASES: dict[str, str] = {
    "OVER_THE_SHOULDER_ADJUST": "OVER_SHOULDER_ADJUST",
    "LINE": "LINE_DRILL",
    "PASS_PRO-MIRROR_DRILL": "PASS_PRO_MIRROR_DRILL",
}

NUMERIC_FEATURE_KEYS = [
    "duration_s",
    "path_length_yd",
    "net_displacement_yd",
    "path_efficiency",
    "peak_speed_yd_s",
    "raw_peak_speed_yd_s",
    "p90_speed_yd_s",
    "burst_accel_p80_yd_s2",
    "raw_burst_accel_p80_yd_s2",
    "decel_mag_median_yd_s2",
    "total_active_turn_deg",
    "turn_duration_s",
    "speed_retention_ratio",
    "reaccel_1s_delta_yd_s",
    "time_to_recover_80pct_s",
]

IQR_KEYS = [
    "peak_speed_yd_s",
    "burst_accel_p80_yd_s2",
    "decel_mag_median_yd_s2",
    "speed_retention_ratio",
]


def canonicalize_drill(drill_name: str) -> tuple[str, bool]:
    """Map verified syntactic drill aliases to canonical drill name."""
    canon = DRILL_ALIASES.get(drill_name, drill_name)
    return canon, canon != drill_name


def _read_combine_table(path: Path, cols: list[str]) -> pa.Table:
    hdr = set(read_csv_header(path))
    present = [c for c in cols if c in hdr]
    return pa_csv.read_csv(
        path,
        read_options=pa_csv.ReadOptions(block_size=16 * 1024 * 1024),
        parse_options=PARSE_OPTS,
        convert_options=pa_csv.ConvertOptions(
            strings_can_be_null=True,
            quoted_strings_can_be_null=True,
            null_values=NULL_VALUES,
            include_columns=present,
        ),
    )


def _median_or_none(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return None
    return float(np.median(clean))


def _iqr_or_none(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None and np.isfinite(v)]
    if len(clean) < 2:
        return None
    return float(np.quantile(clean, 0.75) - np.quantile(clean, 0.25))


def _dominant_reason(reasons: list[str | None]) -> str | None:
    non_null = [r for r in reasons if r is not None]
    if not non_null:
        return None
    return Counter(non_null).most_common(1)[0][0]


def _save_anonymized_qa_plot(
    out_path: Path,
    title: str,
    t_s: np.ndarray,
    s_raw: np.ndarray,
    dir_deg: np.ndarray,
    feat: dict[str, Any],
) -> None:
    """Render anonymized multi-panel QA plot (time, speed, signed accel, heading)."""
    order = np.argsort(t_s, kind="mergesort")
    tv = t_s[order] - t_s[order][0]
    sv = s_raw[order]
    dv = dir_deg[order]
    if len(tv) < 2:
        return
    s_sm, a_sm, a_raw = smooth_speed_and_accel(tv, sv)

    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(tv, sv, color="#888888", linewidth=1.0, label="raw s (yd/s)")
    axes[0].plot(tv, s_sm, color="#1f77b4", linewidth=2.0, label="smoothed s (0.5s SG)")
    axes[0].set_ylabel("Speed (yd/s)")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(title, fontsize=10)

    axes[1].plot(tv, a_raw, color="#bbbbbb", linewidth=0.9, label="raw grad(s)")
    axes[1].plot(tv, a_sm, color="#d62728", linewidth=1.8, label="smoothed signed a")
    axes[1].axhline(0.0, color="#333333", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("Signed Accel (yd/s^2)")
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(tv, dv, color="#2ca02c", linewidth=1.4)
    axes[2].set_ylabel("Heading (deg)")
    axes[2].set_xlabel("Elapsed Time (s)")
    axes[2].set_ylim(-5, 365)

    meta_text = (
        f"qc={feat['qc_flag']} valid={feat['valid_attempt']} "
        f"burst={feat['burst_accel_p80_yd_s2']:.2f} " if feat["burst_accel_p80_yd_s2"] is not None else f"qc={feat['qc_flag']} burst=NULL({feat['burst_reason']}) "
    ) + (
        f"decel={feat['decel_mag_median_yd_s2']:.2f} " if feat["decel_mag_median_yd_s2"] is not None else f"decel=NULL({feat['decel_reason']}) "
    ) + (
        f"ret={feat['speed_retention_ratio']:.2f}" if feat["speed_retention_ratio"] is not None else f"turn=NULL({feat['turn_reason']})"
    )
    fig.text(0.5, 0.01, meta_text, ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def extract_combine_features(
    raw_dir: Path,
    out_dir: Path,
    audit_dir: Path,
    qa_plots_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract player x canonical_drill_name kinematics features from Combine inputs only."""
    players = _read_combine_table(raw_dir / "players.csv", ["nfl_id", "draft_year"])
    combine_res = _read_combine_table(raw_dir / "combine_results.csv", ["nfl_id", "combine_position"])
    ct = _read_combine_table(
        raw_dir / "combine_tracking.csv",
        ["draft_year", "event_id", "nfl_id", "entity_type", "time", "drill_type", "drill_name", "attempt", "x", "y", "s", "dir"],
    )

    valid_player_dy: dict[int, int] = {}
    for nid, dy in zip(players["nfl_id"].to_pylist(), players["draft_year"].to_pylist()):
        if nid is not None and dy is not None:
            valid_player_dy[int(nid)] = int(dy)

    cpos_map: dict[int, str] = {}
    for nid, pos in zip(combine_res["nfl_id"].to_pylist(), combine_res["combine_position"].to_pylist()):
        if nid is not None and pos is not None:
            cpos_map[int(nid)] = str(pos)

    # Filter strictly to documented PLAYER entity
    ct_p = ct.filter(pc.equal(ct["entity_type"], "PLAYER"))
    t_ns = pc.cast(ct_p["time"], pa.timestamp("ns"))
    tbl = ct_p.append_column("_t_ns", t_ns)

    attempt_keys = ["draft_year", "event_id", "nfl_id", "drill_type", "drill_name", "attempt"]
    # Sort stably by attempt keys, preserving original intra-attempt order to detect out-of-order inputs
    order = pc.sort_indices(tbl, sort_keys=[(k, "ascending") for k in attempt_keys]).to_numpy(zero_copy_only=False)

    dy_arr = tbl["draft_year"].to_numpy(zero_copy_only=False)[order]
    nid_arr = tbl["nfl_id"].to_numpy(zero_copy_only=False)[order]
    dn_arr = tbl["drill_name"].to_numpy(zero_copy_only=False)[order]
    t_arr = tbl["_t_ns"].to_numpy(zero_copy_only=False).view("int64")[order].astype(np.float64) / 1e9
    x_arr = tbl["x"].to_numpy(zero_copy_only=False).astype(np.float64)[order]
    y_arr = tbl["y"].to_numpy(zero_copy_only=False).astype(np.float64)[order]
    s_arr = tbl["s"].to_numpy(zero_copy_only=False).astype(np.float64)[order]
    d_arr = tbl["dir"].to_numpy(zero_copy_only=False).astype(np.float64)[order]

    n = len(t_arr)
    boundary = np.zeros(n, dtype=bool)
    if n > 0:
        boundary[0] = True
        for k in attempt_keys:
            v = tbl[k].to_numpy(zero_copy_only=False)[order]
            boundary[1:] |= (v[1:] != v[:-1])

    starts = np.flatnonzero(boundary)
    ends = np.append(starts[1:], n)

    grouped_attempts: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    qa_plot_candidates: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], int]]] = defaultdict(list)

    total_attempts_processed = 0
    total_valid_attempts = 0
    rejection_counter: Counter[str] = Counter()
    smoothing_diffs_burst: list[float] = []
    smoothing_diffs_peak: list[float] = []

    for st, en in zip(starts, ends):
        raw_nid = nid_arr[st]
        if raw_nid is None:
            continue
        pid = int(raw_nid)
        if pid not in valid_player_dy:
            continue

        raw_dn = str(dn_arr[st])
        canon_dn, alias_used = canonicalize_drill(raw_dn)
        feat = extract_attempt_kinematics(
            t_arr[st:en],
            x_arr[st:en],
            y_arr[st:en],
            s_arr[st:en],
            d_arr[st:en],
        )
        feat["drill_alias_applied"] = alias_used
        feat["draft_year"] = int(dy_arr[st]) if dy_arr[st] is not None else valid_player_dy[pid]
        grouped_attempts[(pid, canon_dn)].append(feat)

        total_attempts_processed += 1
        if feat["valid_attempt"]:
            total_valid_attempts += 1
            if feat["burst_accel_p80_yd_s2"] is not None and feat["raw_burst_accel_p80_yd_s2"] is not None:
                smoothing_diffs_burst.append(abs(feat["burst_accel_p80_yd_s2"] - feat["raw_burst_accel_p80_yd_s2"]))
            if feat["peak_speed_yd_s"] is not None and feat["raw_peak_speed_yd_s"] is not None:
                smoothing_diffs_peak.append(abs(feat["peak_speed_yd_s"] - feat["raw_peak_speed_yd_s"]))
        else:
            rejection_counter[str(feat["attempt_reason"])] += 1

        cpos = cpos_map.get(pid, "UNK")
        if qa_plots_dir is not None and cpos in {"TE", "DB"} and canon_dn in {
            "FORTY_YARD_DASH",
            "GAUNTLET_DRILL",
            "IN_ROUTE_LEFT",
            "HOOK_ROUTE_RIGHT",
            "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION",
            "BOX_DRILL",
        }:
            if len(qa_plot_candidates[(cpos, canon_dn)]) < 4:
                qa_plot_candidates[(cpos, canon_dn)].append(
                    (t_arr[st:en], s_arr[st:en], d_arr[st:en], feat, feat["draft_year"])
                )

    if qa_plots_dir is not None:
        for (cpos, canon_dn), samples in sorted(qa_plot_candidates.items()):
            for idx, (ts, ss, ds, feat, dy) in enumerate(samples, start=1):
                fname = f"{cpos}_{canon_dn}_sample{idx}.png"
                title = f"{cpos} | {canon_dn} | cohort={dy} | sample #{idx}"
                _save_anonymized_qa_plot(qa_plots_dir / fname, title, ts, ss, ds, feat)

    # Aggregate strictly within (player_id, canonical_drill_name)
    out_rows: list[dict[str, Any]] = []
    pos_drill_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"players": 0, "valid_players": 0, "ge2_valid_players": 0, "burst_valid": 0, "decel_valid": 0, "turn_valid": 0, "recov_valid": 0}
    )

    for (pid, canon_dn) in sorted(grouped_attempts):
        attempts = grouped_attempts[(pid, canon_dn)]
        valid_atts = [a for a in attempts if a["valid_attempt"]]
        invalid_atts = [a for a in attempts if not a["valid_attempt"]]

        n_raw = len(attempts)
        n_val = len(valid_atts)
        n_rej = len(invalid_atts)
        if n_val == 0:
            q_flag = "ALL_INVALID"
        elif n_rej > 0:
            q_flag = "PARTIAL_REJECTED"
        else:
            q_flag = "PASS"

        rej_reasons = sorted({str(a["attempt_reason"]) for a in invalid_atts if a["attempt_reason"] is not None})
        cpos = cpos_map.get(pid)
        dy = attempts[0]["draft_year"]
        alias_applied = any(a["drill_alias_applied"] for a in attempts)

        row: dict[str, Any] = {
            "player_id": pid,
            "feature_version": FEATURE_VERSION,
            "draft_year": dy,
            "combine_position": cpos,
            "canonical_drill_name": canon_dn,
            "drill_alias_applied": alias_applied,
            "n_raw_attempts": n_raw,
            "n_valid_attempts": n_val,
            "n_rejected_attempts": n_rej,
            "quality_flag": q_flag,
            "rejection_reasons": ",".join(rej_reasons) if rej_reasons else None,
        }

        for key in NUMERIC_FEATURE_KEYS:
            row[f"{key}_median"] = _median_or_none([a[key] for a in valid_atts])
        for key in IQR_KEYS:
            row[f"{key}_iqr"] = _iqr_or_none([a[key] for a in valid_atts])

        row["burst_reason"] = None if row["burst_accel_p80_yd_s2_median"] is not None else (_dominant_reason([a["burst_reason"] for a in attempts]) or "INSUFFICIENT_PHASE")
        row["decel_reason"] = None if row["decel_mag_median_yd_s2_median"] is not None else (_dominant_reason([a["decel_reason"] for a in attempts]) or "INSUFFICIENT_PHASE")
        row["turn_reason"] = None if row["speed_retention_ratio_median"] is not None else (_dominant_reason([a["turn_reason"] for a in attempts]) or "NO_TURN_EVENT")
        row["reaccel_reason"] = None if row["time_to_recover_80pct_s_median"] is not None else (_dominant_reason([a["reaccel_reason"] for a in attempts]) or "CENSORED")

        out_rows.append(row)

        if cpos in {"TE", "DB", "DL"}:
            st = pos_drill_stats[(cpos, canon_dn)]
            st["players"] += 1
            if n_val >= 1:
                st["valid_players"] += 1
            if n_val >= 2:
                st["ge2_valid_players"] += 1
            if row["burst_accel_p80_yd_s2_median"] is not None:
                st["burst_valid"] += 1
            if row["decel_mag_median_yd_s2_median"] is not None:
                st["decel_valid"] += 1
            if row["speed_retention_ratio_median"] is not None:
                st["turn_valid"] += 1
            if row["time_to_recover_80pct_s_median"] is not None:
                st["recov_valid"] += 1

    fields = [
        ("player_id", pa.int64()),
        ("feature_version", pa.string()),
        ("draft_year", pa.int64()),
        ("combine_position", pa.string()),
        ("canonical_drill_name", pa.string()),
        ("drill_alias_applied", pa.bool_()),
        ("n_raw_attempts", pa.int64()),
        ("n_valid_attempts", pa.int64()),
        ("n_rejected_attempts", pa.int64()),
        ("quality_flag", pa.string()),
        ("rejection_reasons", pa.string()),
    ]
    for key in NUMERIC_FEATURE_KEYS:
        fields.append((f"{key}_median", pa.float64()))
    for key in IQR_KEYS:
        fields.append((f"{key}_iqr", pa.float64()))
    fields.extend([
        ("burst_reason", pa.string()),
        ("decel_reason", pa.string()),
        ("turn_reason", pa.string()),
        ("reaccel_reason", pa.string()),
    ])
    schema = pa.schema(fields)

    out_table = pa.Table.from_pylist(out_rows, schema=schema)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = out_dir / "combine_features.parquet"
    tmp_parquet = out_dir / ".combine_features.parquet.tmp"
    pq.write_table(out_table, tmp_parquet)
    tmp_parquet.replace(out_parquet)

    logical_hash = hashlib.sha256(json.dumps(out_rows, sort_keys=True).encode("utf-8")).hexdigest()

    qc_summary = {
        "feature_version": FEATURE_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "output_parquet": str(out_parquet),
        "row_count": len(out_rows),
        "unique_players": len({r["player_id"] for r in out_rows}),
        "unique_canonical_drills": len({r["canonical_drill_name"] for r in out_rows}),
        "logical_hash": logical_hash,
        "total_attempts_processed": total_attempts_processed,
        "total_valid_attempts": total_valid_attempts,
        "rejected_attempt_reasons": dict(sorted(rejection_counter.items())),
        "smoothing_sensitivity": {
            "burst_accel_abs_diff_median_p95": (
                [float(np.median(smoothing_diffs_burst)), float(np.quantile(smoothing_diffs_burst, 0.95))]
                if smoothing_diffs_burst
                else None
            ),
            "peak_speed_abs_diff_median_p95": (
                [float(np.median(smoothing_diffs_peak)), float(np.quantile(smoothing_diffs_peak, 0.95))]
                if smoothing_diffs_peak
                else None
            ),
        },
        "position_drill_completeness": {
            f"{pos}|{dn}": stats for (pos, dn), stats in sorted(pos_drill_stats.items())
        },
    }

    audit_dir.mkdir(parents=True, exist_ok=True)
    qc_path = audit_dir / "combine_features_qc.json"
    tmp_qc = audit_dir / ".combine_features_qc.json.tmp"
    tmp_qc.write_text(json.dumps(qc_summary, indent=2), encoding="utf-8")
    tmp_qc.replace(qc_path)

    # Write data_run_manifest.json recording exact inputs/outputs/script hashes
    input_hashes = {}
    for fname in ["players.csv", "combine_results.csv", "combine_tracking.csv"]:
        fpath = raw_dir / fname
        if fpath.exists():
            input_hashes[fname] = {"bytes": fpath.stat().st_size, "sha256": sha256_file(fpath)}

    manifest = {
        "schema_version": "1.0.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feature_version": FEATURE_VERSION,
        "script_hashes": {
            "execution/extract_combine_features.py": sha256_file(Path(__file__)),
            "src/kinematics.py": sha256_file(_REPO_ROOT / "src" / "kinematics.py"),
        },
        "inputs": input_hashes,
        "output": {
            "combine_features.parquet": {
                "row_count": len(out_rows),
                "logical_hash": logical_hash,
            }
        },
        "drill_aliases_applied": DRILL_ALIASES,
        "outcome_data_accessed": False,
    }
    man_path = audit_dir / "data_run_manifest.json"
    tmp_man = audit_dir / ".data_run_manifest.json.tmp"
    tmp_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_man.replace(man_path)

    return qc_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract deterministic Combine features (DATA-05).")
    parser.add_argument("--raw-dir", type=Path, default=Path("nfl-big-data-bowl-2027"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--audit-dir", type=Path, default=Path("artifacts/summaries"))
    parser.add_argument("--qa-plots-dir", type=Path, default=Path("artifacts/qa_plots"))
    args = parser.parse_args()
    extract_combine_features(args.raw_dir, args.out_dir, args.audit_dir, args.qa_plots_dir)


if __name__ == "__main__":
    main()
