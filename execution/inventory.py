"""Deterministic dataset inventory and schema audit for NFL Big Data Bowl 2027."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv

NULL_VALUES = ["", "NA", "N/A", "null", "NULL", "None", "NaN", "nan"]
PARSE_OPTS = pa_csv.ParseOptions(newlines_in_values=True)


def _read_csv_table(
    path: Path,
    include_columns: list[str] | None = None,
    block_size: int = 16 * 1024 * 1024,
) -> pa.Table:
    """Read a CSV file safely with explicit null handling and multiline quoted fields."""
    read_opts = pa_csv.ReadOptions(block_size=block_size)
    conv_opts = pa_csv.ConvertOptions(
        strings_can_be_null=True,
        quoted_strings_can_be_null=True,
        null_values=NULL_VALUES,
        include_columns=include_columns,
    )
    return pa_csv.read_csv(path, read_options=read_opts, parse_options=PARSE_OPTS, convert_options=conv_opts)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest without loading whole file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv_header(path: Path) -> list[str]:
    """Read only the CSV header row using Python's csv module."""
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        try:
            return next(reader)
        except StopIteration:
            return []


def _open_arrow_stream(
    path: Path,
    block_size: int,
    force_string_cols: dict[str, pa.DataType] | None = None,
) -> pa_csv.CSVStreamingReader:
    read_opts = pa_csv.ReadOptions(block_size=block_size)
    convert_opts = pa_csv.ConvertOptions(
        strings_can_be_null=True,
        quoted_strings_can_be_null=True,
        null_values=NULL_VALUES,
        column_types=force_string_cols,
    )
    return pa_csv.open_csv(
        path,
        read_options=read_opts,
        parse_options=PARSE_OPTS,
        convert_options=convert_opts,
    )


def stream_csv_file_stats(
    path: Path,
    unique_col: str | None = None,
    block_size: int = 16 * 1024 * 1024,
) -> dict[str, Any]:
    """Stream a CSV file via PyArrow to get exact row count, types, and null counts."""
    header = read_csv_header(path)
    byte_size = path.stat().st_size
    sha256 = sha256_file(path)

    if not header:
        return {
            "basename": path.name,
            "bytes": byte_size,
            "sha256": sha256,
            "row_count": 0,
            "columns": [],
            "parse_mode": "empty",
            "parse_warnings": [],
            "unique_col_values": [],
        }

    parse_mode = "typed_stream"
    parse_warnings: list[str] = []

    def _scan(force_types: dict[str, pa.DataType] | None) -> tuple[pa.Schema, int, dict[str, int], set[Any]]:
        reader = _open_arrow_stream(path, block_size=block_size, force_string_cols=force_types)
        schema = reader.schema
        null_counts = {name: 0 for name in schema.names}
        total_rows = 0
        uniques: set[Any] = set()
        for batch in reader:
            total_rows += batch.num_rows
            for idx, name in enumerate(schema.names):
                null_counts[name] += int(batch.column(idx).null_count)
            if unique_col and unique_col in schema.names:
                col_arr = pc.unique(batch.column(schema.get_field_index(unique_col)))
                for val in col_arr.to_pylist():
                    if val is not None:
                        uniques.add(val)
        return schema, total_rows, null_counts, uniques

    try:
        schema, total_rows, null_counts, uniques = _scan(None)
    except pa.ArrowInvalid as exc:
        parse_mode = "string_fallback_after_type_conflict"
        parse_warnings.append(f"ArrowInvalid during typed stream: {exc}")
        force_all_str = {col: pa.string() for col in header}
        schema, total_rows, null_counts, uniques = _scan(force_all_str)

    columns = [
        {
            "name": field.name,
            "arrow_type": str(field.type),
            "null_count": null_counts[field.name],
            "non_null_count": total_rows - null_counts[field.name],
        }
        for field in schema
    ]

    result: dict[str, Any] = {
        "basename": path.name,
        "bytes": byte_size,
        "sha256": sha256,
        "row_count": total_rows,
        "column_count": len(columns),
        "header_matches_schema": header == schema.names,
        "parse_mode": parse_mode,
        "parse_warnings": parse_warnings,
        "columns": columns,
    }
    if unique_col:
        result["unique_col"] = unique_col
        result["unique_col_values"] = sorted(uniques, key=lambda x: str(x))
    return result


def _value_counts_dict(arr: pa.Array | pa.ChunkedArray) -> dict[str, int]:
    """Return sorted frequency dictionary including explicit <NULL> bucket."""
    vc = pc.value_counts(arr)
    counts: dict[str, int] = {}
    for entry in vc.to_pylist():
        val = entry["values"]
        key = "<NULL>" if val is None else str(val)
        counts[key] = int(entry["counts"])
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _composite_unique_count(table: pa.Table, keys: list[str]) -> tuple[int, int]:
    """Return (non_null_key_rows, unique_composite_key_rows)."""
    sub = table.select(keys)
    mask = None
    for k in keys:
        not_null = pc.is_valid(sub.column(k))
        mask = not_null if mask is None else pc.and_(mask, not_null)
    valid = sub.filter(mask) if mask is not None else sub
    if valid.num_rows == 0:
        return 0, 0
    grouped = valid.group_by(keys).aggregate([])
    return int(valid.num_rows), int(grouped.num_rows)


def audit_players_and_combine(raw_dir: Path) -> dict[str, Any]:
    """Audit players.csv, combine_results.csv, games.csv, and player_career_successes.csv."""
    out: dict[str, Any] = {}

    players_path = raw_dir / "players.csv"
    if players_path.exists():
        players = _read_csv_table(players_path)
        nn_id, uq_id = _composite_unique_count(players, ["nfl_id"])
        out["players"] = {
            "rows": players.num_rows,
            "non_null_nfl_id_rows": nn_id,
            "unique_nfl_id": uq_id,
            "by_draft_year": _value_counts_dict(players.column("draft_year")) if "draft_year" in players.column_names else {},
            "by_nfl_position": _value_counts_dict(players.column("nfl_position")) if "nfl_position" in players.column_names else {},
        }

    comb_path = raw_dir / "combine_results.csv"
    if comb_path.exists():
        comb = _read_csv_table(comb_path)
        nn_id, uq_id = _composite_unique_count(comb, ["nfl_id"])
        nn_dy_id, uq_dy_id = _composite_unique_count(comb, ["draft_year", "nfl_id"])
        pos_col = "combine_position" if "combine_position" in comb.column_names else None
        out["combine_results"] = {
            "rows": comb.num_rows,
            "non_null_nfl_id_rows": nn_id,
            "unique_nfl_id": uq_id,
            "non_null_draft_year_nfl_id_rows": nn_dy_id,
            "unique_draft_year_nfl_id": uq_dy_id,
            "by_draft_year": _value_counts_dict(comb.column("draft_year")) if "draft_year" in comb.column_names else {},
            "by_combine_position": _value_counts_dict(comb.column(pos_col)) if pos_col else {},
        }
        if players_path.exists():
            p_ids = {v for v in players.column("nfl_id").to_pylist() if v is not None}
            c_ids = {v for v in comb.column("nfl_id").to_pylist() if v is not None}
            out["combine_results"]["matched_to_players_nfl_id"] = len(p_ids & c_ids)
            out["combine_results"]["combine_only_nfl_id"] = len(c_ids - p_ids)
            out["combine_results"]["players_without_combine"] = len(p_ids - c_ids)

    games_path = raw_dir / "games.csv"
    if games_path.exists():
        games = _read_csv_table(games_path)
        nn_gid, uq_gid = _composite_unique_count(games, ["game_id"])
        out["games"] = {
            "rows": games.num_rows,
            "non_null_game_id_rows": nn_gid,
            "unique_game_id": uq_gid,
            "by_season": _value_counts_dict(games.column("season")) if "season" in games.column_names else {},
            "by_season_type": _value_counts_dict(games.column("season_type")) if "season_type" in games.column_names else {},
        }

    pcs_path = raw_dir / "player_career_successes.csv"
    if pcs_path.exists():
        pcs = _read_csv_table(pcs_path)
        nn_id, uq_id = _composite_unique_count(pcs, ["nfl_id"])
        out["player_career_successes"] = {
            "rows": pcs.num_rows,
            "non_null_nfl_id_rows": nn_id,
            "unique_nfl_id": uq_id,
        }
        if players_path.exists():
            p_ids = {v for v in players.column("nfl_id").to_pylist() if v is not None}
            pcs_ids = {v for v in pcs.column("nfl_id").to_pylist() if v is not None}
            out["player_career_successes"]["matched_to_players_nfl_id"] = len(p_ids & pcs_ids)
            out["player_career_successes"]["players_without_career_row"] = len(p_ids - pcs_ids)

    return out


def _parse_iso_to_epoch_ns(time_arr: pa.ChunkedArray | pa.Array) -> np.ndarray:
    """Parse timestamp strings via PyArrow strptime/cast into int64 nanoseconds."""
    if pa.types.is_timestamp(time_arr.type):
        ts = pc.cast(time_arr, pa.timestamp("ns"))
        return ts.to_numpy(zero_copy_only=False).view("int64")
    # Try ISO8601 parsing in PyArrow
    ts = pc.cast(time_arr, pa.timestamp("ns"))
    return ts.to_numpy(zero_copy_only=False).view("int64")


def audit_combine_tracking(
    raw_dir: Path,
    players_ids: set[Any] | None = None,
    combine_pos: dict[Any, str] | None = None,
) -> dict[str, Any]:
    """Audit combine_tracking.csv entity types, keys, cadence, and physics."""
    ct_path = raw_dir / "combine_tracking.csv"
    if not ct_path.exists():
        return {"present": False}

    ct = _read_csv_table(ct_path)

    entity_counts = _value_counts_dict(ct.column("entity_type")) if "entity_type" in ct.column_names else {}

    # Check non-PLAYER entity nfl_id overlap with players.csv
    non_player_id_overlap = None
    if "entity_type" in ct.column_names and "nfl_id" in ct.column_names and players_ids is not None:
        non_player_mask = pc.not_equal(ct.column("entity_type"), "PLAYER")
        non_player_tbl = ct.filter(non_player_mask)
        non_p_ids = {v for v in non_player_tbl.column("nfl_id").to_pylist() if v is not None}
        non_player_id_overlap = {
            "non_player_rows": non_player_tbl.num_rows,
            "unique_non_player_nfl_id": len(non_p_ids),
            "overlap_with_players_csv": len(non_p_ids & players_ids),
        }

    player_tbl = ct.filter(pc.equal(ct.column("entity_type"), "PLAYER")) if "entity_type" in ct.column_names else ct

    key_candidates = [
        ["draft_year", "event_id", "nfl_id", "drill_type", "drill_name", "attempt"],
        ["event_id", "nfl_id", "drill_type", "drill_name", "attempt"],
        ["nfl_id", "drill_type", "drill_name", "attempt"],
        ["nfl_id", "drill_name", "attempt"],
        ["nfl_id", "attempt"],
    ]
    key_stats: dict[str, Any] = {}
    for keys in key_candidates:
        if all(k in player_tbl.column_names for k in keys):
            nn_rows, uq_rows = _composite_unique_count(player_tbl, keys)
            key_stats[",".join(keys)] = {
                "non_null_key_rows": nn_rows,
                "unique_combinations": uq_rows,
            }

    # Check frame-level uniqueness with time
    full_frame_key = ["draft_year", "event_id", "nfl_id", "drill_type", "drill_name", "attempt", "time"]
    frame_key_stats = {}
    if all(k in player_tbl.column_names for k in full_frame_key):
        nn_rows, uq_rows = _composite_unique_count(player_tbl, full_frame_key)
        frame_key_stats = {
            "key": ",".join(full_frame_key),
            "non_null_rows": nn_rows,
            "unique_rows": uq_rows,
            "duplicate_frame_key_rows": nn_rows - uq_rows,
        }

    # Cadence and kinematics consistency on PLAYER rows
    # Sort by full attempt key + original row index + time to detect input out-of-order and exact dt
    attempt_cols = [c for c in ["draft_year", "event_id", "nfl_id", "drill_type", "drill_name", "attempt"] if c in player_tbl.column_names]
    time_sample_vals = [str(v) for v in player_tbl.column("time").slice(0, 5).to_pylist() if v is not None] if "time" in player_tbl.column_names else []

    cadence_stats: dict[str, Any] = {}
    physics_stats: dict[str, Any] = {}
    drill_coverage: dict[str, Any] = {}

    if attempt_cols and "time" in player_tbl.column_names:
        # Build numpy arrays for fast vectorized audit on ~80MB table (~1M rows)
        t_ns = _parse_iso_to_epoch_ns(player_tbl.column("time"))
        t_valid = pc.is_valid(player_tbl.column("time")).to_numpy(zero_copy_only=False)
        n = len(t_ns)

        # Use Arrow sort_indices on attempt_cols + time for stable deterministic grouping
        tbl_with_t = player_tbl.append_column("_t_ns", pa.array(t_ns, type=pa.int64()))
        sort_spec = [(c, "ascending") for c in attempt_cols] + [("_t_ns", "ascending")]
        order = pc.sort_indices(tbl_with_t, sort_keys=sort_spec).to_numpy(zero_copy_only=False)

        t_sorted = t_ns[order]
        t_valid_sorted = t_valid[order]
        # Identify attempt boundaries in sorted order
        boundary = np.zeros(n, dtype=bool)
        if n > 0:
            boundary[0] = True
            for c in attempt_cols:
                vals = tbl_with_t.column(c).to_numpy(zero_copy_only=False)[order]
                boundary[1:] |= (vals[1:] != vals[:-1])

        same_attempt = ~boundary
        same_attempt[0] = False
        dt_sec = (t_sorted[1:] - t_sorted[:-1]) / 1e9
        valid_pair = same_attempt[1:] & t_valid_sorted[1:] & t_valid_sorted[:-1]

        dt_in_attempt = dt_sec[valid_pair]
        zero_dt = int(np.sum(dt_in_attempt == 0))
        neg_dt = int(np.sum(dt_in_attempt < 0))
        pos_dt = dt_in_attempt[dt_in_attempt > 0]
        gap_gt_0_15 = int(np.sum(pos_dt > 0.15))
        gap_gt_0_25 = int(np.sum(pos_dt > 0.25))

        cadence_stats = {
            "player_rows": n,
            "unique_attempts": int(np.sum(boundary)),
            "in_attempt_pairs": int(np.sum(valid_pair)),
            "zero_dt_pairs": zero_dt,
            "negative_dt_pairs": neg_dt,
            "positive_dt_pairs": int(len(pos_dt)),
            "gap_gt_0_15s_pairs": gap_gt_0_15,
            "gap_gt_0_25s_pairs": gap_gt_0_25,
            "dt_pos_min": float(np.min(pos_dt)) if len(pos_dt) else None,
            "dt_pos_p01": float(np.quantile(pos_dt, 0.01)) if len(pos_dt) else None,
            "dt_pos_median": float(np.median(pos_dt)) if len(pos_dt) else None,
            "dt_pos_p99": float(np.quantile(pos_dt, 0.99)) if len(pos_dt) else None,
            "dt_pos_max": float(np.max(pos_dt)) if len(pos_dt) else None,
            "time_format_example_shapes": [f"len={len(s)}" for s in time_sample_vals[:2]],
        }

        # Physical checks on contiguous intervals (0.05 <= dt <= 0.15)
        x = player_tbl.column("x").to_numpy(zero_copy_only=False).astype(np.float64)[order]
        y = player_tbl.column("y").to_numpy(zero_copy_only=False).astype(np.float64)[order]
        s = player_tbl.column("s").to_numpy(zero_copy_only=False).astype(np.float64)[order]
        a = player_tbl.column("a").to_numpy(zero_copy_only=False).astype(np.float64)[order]
        dis = player_tbl.column("dis").to_numpy(zero_copy_only=False).astype(np.float64)[order]
        dir_deg = player_tbl.column("dir").to_numpy(zero_copy_only=False).astype(np.float64)[order]

        contig = (
            valid_pair
            & (dt_sec > 0.05)
            & (dt_sec <= 0.15)
            & np.isfinite(x[1:])
            & np.isfinite(x[:-1])
            & np.isfinite(y[1:])
            & np.isfinite(y[:-1])
            & np.isfinite(dis[1:])
            & np.isfinite(s[1:])
        )
        dx = x[1:] - x[:-1]
        dy = y[1:] - y[:-1]
        disp = np.hypot(dx, dy)
        coord_speed = disp[contig] / dt_sec[contig]
        dis_step = dis[1:][contig]
        s_step = s[1:][contig]
        dis_diff = np.abs(dis_step - disp[contig])
        speed_diff = np.abs(s_step - coord_speed)

        finite_a = a[np.isfinite(a)]
        finite_s = s[np.isfinite(s)]
        finite_dir = dir_deg[np.isfinite(dir_deg)]

        def _quantiles4(arr: np.ndarray) -> list[float] | None:
            if len(arr) == 0:
                return None
            return [
                float(np.quantile(arr, 0.50)),
                float(np.quantile(arr, 0.95)),
                float(np.quantile(arr, 0.99)),
                float(np.max(arr)),
            ]

        physics_stats = {
            "contiguous_0_05_to_0_15_pairs": int(np.sum(contig)),
            "x_min_max": [float(np.nanmin(x)), float(np.nanmax(x))] if np.any(np.isfinite(x)) else None,
            "y_min_max": [float(np.nanmin(y)), float(np.nanmax(y))] if np.any(np.isfinite(y)) else None,
            "s_min_median_max": [float(np.min(finite_s)), float(np.median(finite_s)), float(np.max(finite_s))] if len(finite_s) else None,
            "a_min_median_max": [float(np.min(finite_a)), float(np.median(finite_a)), float(np.max(finite_a))] if len(finite_a) else None,
            "a_negative_fraction": float(np.mean(finite_a < 0)) if len(finite_a) else None,
            "dir_min_max": [float(np.min(finite_dir)), float(np.max(finite_dir))] if len(finite_dir) else None,
            "abs_dis_minus_hypot_p50_p95_p99_max": _quantiles4(dis_diff),
            "abs_s_minus_coord_speed_p50_p95_p99_max": _quantiles4(speed_diff),
        }

        # Drill / draft_year / position unique player & attempt counts
        attempt_tbl = tbl_with_t.take(order).filter(pa.array(boundary))
        by_drill: dict[str, Any] = {}
        dy_col = attempt_tbl.column("draft_year").to_pylist()
        dt_col = attempt_tbl.column("drill_type").to_pylist()
        dn_col = attempt_tbl.column("drill_name").to_pylist()
        nid_col = attempt_tbl.column("nfl_id").to_pylist()

        drill_buckets: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
        pos_drill_players: dict[tuple[str, Any, Any], set[Any]] = {}
        for dy, dt_val, dn_val, nid in zip(dy_col, dt_col, dn_col, nid_col):
            k = (dy, dt_val, dn_val)
            b = drill_buckets.setdefault(k, {"attempts": 0, "players": set()})
            b["attempts"] += 1
            b["players"].add(nid)
            if combine_pos is not None:
                pos = combine_pos.get(nid, "<UNMATCHED>")
                pos_drill_players.setdefault((pos, str(dy), str(dn_val)), set()).add(nid)

        for (dy, dt_val, dn_val), b in sorted(drill_buckets.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]), str(kv[0][2]))):
            by_drill[f"{dy}|{dt_val}|{dn_val}"] = {
                "draft_year": dy,
                "drill_type": dt_val,
                "drill_name": dn_val,
                "attempts": b["attempts"],
                "unique_players": len(b["players"]),
            }

        pos_summary: dict[str, dict[str, dict[str, int]]] = {}
        for (pos, dy, dn), pids in sorted(pos_drill_players.items()):
            pos_summary.setdefault(pos, {}).setdefault(dy, {})[dn] = len(pids)

        drill_coverage = {
            "by_year_drill": by_drill,
            "unique_players_by_combine_position_year_drill": pos_summary,
        }

    return {
        "present": True,
        "total_rows": ct.num_rows,
        "entity_type_counts": entity_counts,
        "non_player_id_overlap": non_player_id_overlap,
        "player_rows": player_tbl.num_rows,
        "attempt_key_uniqueness": key_stats,
        "frame_key_uniqueness": frame_key_stats,
        "cadence": cadence_stats,
        "physics_consistency": physics_stats,
        "drill_coverage": drill_coverage,
    }


def audit_player_play_and_games(
    raw_dir: Path,
    players_pos: dict[Any, str],
    combine_pos: dict[Any, str],
    games_meta: dict[Any, tuple[Any, Any]],
) -> dict[str, Any]:
    """Audit player_play.csv grain, season-type leakage trap, and position linkage."""
    pp_path = raw_dir / "player_play.csv"
    if not pp_path.exists():
        return {"present": False}

    header = set(read_csv_header(pp_path))
    desired_cols = [
        "game_id",
        "play_id",
        "nfl_id",
        "lined_up_position",
        "play_nullified_by_penalty",
        "route_ran",
        "target",
        "rec_yards",
        "yards_after_catch",
        "expected_yards_after_catch",
        "separation_at_pass_forward",
        "cushion",
        "team_coverage_man_zone",
        "coverage_assignment",
        "pass_rushers_encountered",
        "pressure_allowed",
        "sack_allowed",
        "blitzing",
        "time_to_pressure",
    ]
    present_cols = [c for c in desired_cols if c in header]

    pp = _read_csv_table(pp_path, include_columns=present_cols)
    nn_key, uq_key = _composite_unique_count(pp, ["game_id", "play_id", "nfl_id"])

    gids = pp.column("game_id").to_pylist()
    nids = pp.column("nfl_id").to_pylist()

    rows_by_season_type: dict[str, int] = {}
    unmatched_games = 0
    reg_players_by_pos: dict[str, set[Any]] = {}
    reg_players_by_cpos: dict[str, set[Any]] = {}
    all_players_by_pos: dict[str, set[Any]] = {}
    unmatched_players: set[Any] = set()
    reg_route_players_by_pos: dict[str, set[Any]] = {}
    reg_route_players_by_cpos: dict[str, set[Any]] = {}
    reg_routes_by_pos: dict[str, int] = {}

    route_vals = pp.column("route_ran").to_pylist() if "route_ran" in pp.column_names else [None] * len(gids)
    nullified_vals = pp.column("play_nullified_by_penalty").to_pylist() if "play_nullified_by_penalty" in pp.column_names else [None] * len(gids)

    for gid, nid, route_val, nullified in zip(gids, nids, route_vals, nullified_vals):
        meta = games_meta.get(gid)
        if meta is None:
            unmatched_games += 1
            stype = "<UNMATCHED_GAME>"
        else:
            season, stype = meta
            stype = f"{season}|{stype}"
        rows_by_season_type[stype] = rows_by_season_type.get(stype, 0) + 1

        pos = players_pos.get(nid)
        if pos is None:
            unmatched_players.add(nid)
            pos_key = "<UNMATCHED>"
        else:
            pos_key = pos
        all_players_by_pos.setdefault(pos_key, set()).add(nid)

        if meta is not None and str(meta[1]).upper() == "REG":
            reg_players_by_pos.setdefault(pos_key, set()).add(nid)
            cpos_key = combine_pos.get(nid, "<UNMATCHED>")
            reg_players_by_cpos.setdefault(cpos_key, set()).add(nid)
            if route_val is not None:
                reg_route_players_by_pos.setdefault(pos_key, set()).add(nid)
                reg_route_players_by_cpos.setdefault(cpos_key, set()).add(nid)
                reg_routes_by_pos[pos_key] = reg_routes_by_pos.get(pos_key, 0) + 1

    col_null_summary = {}
    for name in pp.column_names:
        c = pp.column(name)
        col_null_summary[name] = {
            "arrow_type": str(c.type),
            "null_count": int(c.null_count),
            "non_null_count": int(pp.num_rows - c.null_count),
        }

    return {
        "present": True,
        "rows": pp.num_rows,
        "non_null_game_play_nfl_rows": nn_key,
        "unique_game_play_nfl": uq_key,
        "unmatched_game_id_rows": unmatched_games,
        "unmatched_unique_nfl_ids": len(unmatched_players),
        "rows_by_season_and_type": dict(sorted(rows_by_season_type.items())),
        "unique_matched_players_all_games_by_pos": {k: len(v) for k, v in sorted(all_players_by_pos.items())},
        "unique_matched_players_REG_by_pos": {k: len(v) for k, v in sorted(reg_players_by_pos.items())},
        "unique_matched_players_REG_by_combine_pos": {k: len(v) for k, v in sorted(reg_players_by_cpos.items())},
        "unique_players_with_nonnull_route_ran_REG_by_pos": {k: len(v) for k, v in sorted(reg_route_players_by_pos.items())},
        "unique_players_with_nonnull_route_ran_REG_by_combine_pos": {k: len(v) for k, v in sorted(reg_route_players_by_cpos.items())},
        "nonnull_route_ran_rows_REG_by_pos": dict(sorted(reg_routes_by_pos.items())),
        "audited_columns_null_summary": col_null_summary,
    }


def build_inventory(raw_dir: Path, out_dir: Path, audit_md: Path) -> dict[str, Any]:
    """Run full inventory + schema/trap audit and write JSON and Markdown outputs."""
    csv_files = sorted(raw_dir.glob("*.csv"))
    file_entries = []
    game_tracking_season_types: dict[str, dict[str, int]] = {}

    # Load games and players lookup first for structural linkage audits
    players_pos: dict[Any, str] = {}
    if (raw_dir / "players.csv").exists():
        pt = _read_csv_table(raw_dir / "players.csv")
        for nid, pos in zip(pt.column("nfl_id").to_pylist(), pt.column("nfl_position").to_pylist()):
            if nid is not None:
                players_pos[nid] = str(pos) if pos is not None else "<NULL>"

    combine_pos: dict[Any, str] = {}
    if (raw_dir / "combine_results.csv").exists():
        ct_res = _read_csv_table(raw_dir / "combine_results.csv")
        if "combine_position" in ct_res.column_names:
            for nid, pos in zip(ct_res.column("nfl_id").to_pylist(), ct_res.column("combine_position").to_pylist()):
                if nid is not None:
                    combine_pos[nid] = str(pos) if pos is not None else "<NULL>"

    games_meta: dict[Any, tuple[Any, Any]] = {}
    if (raw_dir / "games.csv").exists():
        gt = _read_csv_table(raw_dir / "games.csv")
        for gid, season, stype in zip(gt.column("game_id").to_pylist(), gt.column("season").to_pylist(), gt.column("season_type").to_pylist()):
            if gid is not None:
                games_meta[gid] = (season, stype)

    for path in csv_files:
        ucol = "game_id" if path.name.startswith("game_tracking_") else None
        stats = stream_csv_file_stats(path, unique_col=ucol)
        if ucol and "unique_col_values" in stats:
            gids = stats.pop("unique_col_values")
            stype_counts: dict[str, int] = {}
            for gid in gids:
                meta = games_meta.get(gid)
                label = f"{meta[0]}|{meta[1]}" if meta else "<UNMATCHED>"
                stype_counts[label] = stype_counts.get(label, 0) + 1
            stats["unique_game_ids_count"] = len(gids)
            stats["unique_games_by_season_type"] = dict(sorted(stype_counts.items()))
            game_tracking_season_types[path.name] = stats["unique_games_by_season_type"]
        file_entries.append(stats)

    tables_audit = audit_players_and_combine(raw_dir)
    combine_tracking_audit = audit_combine_tracking(
        raw_dir,
        players_ids=set(players_pos.keys()),
        combine_pos=combine_pos,
    )
    player_play_audit = audit_player_play_and_games(
        raw_dir,
        players_pos=players_pos,
        combine_pos=combine_pos,
        games_meta=games_meta,
    )

    payload = {
        "schema_version": "1.0.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw_dir": str(raw_dir),
        "file_count": len(file_entries),
        "files": file_entries,
        "priority1_tables": tables_audit,
        "combine_tracking_audit": combine_tracking_audit,
        "player_play_audit": player_play_audit,
        "game_tracking_games_by_season_type": game_tracking_season_types,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "data_inventory.json"
    tmp_json = out_dir / ".data_inventory.json.tmp"
    tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_json.replace(out_json)

    audit_md.parent.mkdir(parents=True, exist_ok=True)
    tmp_md = audit_md.parent / f".{audit_md.name}.tmp"
    tmp_md.write_text(render_schema_audit_md(payload), encoding="utf-8")
    tmp_md.replace(audit_md)
    return payload


def render_schema_audit_md(payload: dict[str, Any]) -> str:
    """Render concise factual schema_audit.md from inventory payload (no raw rows)."""
    lines = [
        "# Schema & Dataset Audit (`LOCAL_VERIFIED`)",
        "",
        f"- **Generated UTC:** `{payload['generated_utc']}`",
        f"- **Raw directory:** `{payload['raw_dir']}`",
        f"- **CSV files audited:** `{payload['file_count']}`",
        "",
        "## 1. File Manifest",
        "",
        "| File | Bytes | Rows | Columns | Parse Mode | SHA-256 (prefix) |",
        "|---|---:|---:|---:|---|---|",
    ]
    for f in payload["files"]:
        lines.append(
            f"| `{f['basename']}` | {f['bytes']} | {f['row_count']} | {f.get('column_count', 0)} | `{f['parse_mode']}` | `{f['sha256'][:12]}...` |"
        )

    p1 = payload.get("priority1_tables", {})
    lines.extend(["", "## 2. Priority 1 Tables & Identities", ""])
    if "players" in p1:
        pl = p1["players"]
        lines.append(
            f"- `players.csv`: `{pl['rows']}` rows, `{pl['unique_nfl_id']}` unique `nfl_id` (non-null `{pl['non_null_nfl_id_rows']}`)."
        )
        lines.append(f"  - Positions: `{pl['by_nfl_position']}`")
        lines.append(f"  - Draft years: `{pl['by_draft_year']}`")
    if "combine_results" in p1:
        cr = p1["combine_results"]
        lines.append(
            f"- `combine_results.csv`: `{cr['rows']}` rows, `{cr['unique_nfl_id']}` unique `nfl_id`, `{cr['unique_draft_year_nfl_id']}` unique `(draft_year, nfl_id)`."
        )
        lines.append(
            f"  - Match to `players.csv`: matched=`{cr.get('matched_to_players_nfl_id')}`, combine_only=`{cr.get('combine_only_nfl_id')}`, players_without_combine=`{cr.get('players_without_combine')}`."
        )
    if "games" in p1:
        gm = p1["games"]
        lines.append(
            f"- `games.csv`: `{gm['rows']}` rows, `{gm['unique_game_id']}` unique `game_id`, season_types=`{gm['by_season_type']}`, seasons=`{gm['by_season']}`."
        )
    if "player_career_successes" in p1:
        pcs = p1["player_career_successes"]
        lines.append(
            f"- `player_career_successes.csv`: `{pcs['rows']}` rows, `{pcs['unique_nfl_id']}` unique `nfl_id`, matched_to_players=`{pcs.get('matched_to_players_nfl_id')}`."
        )

    ct = payload.get("combine_tracking_audit", {})
    if ct.get("present"):
        lines.extend(["", "## 3. Combine Tracking Audit (`combine_tracking.csv`)", ""])
        lines.append(f"- Total rows: `{ct['total_rows']}`; `entity_type` counts: `{ct['entity_type_counts']}`")
        lines.append(f"- Non-PLAYER `nfl_id` overlap check: `{ct['non_player_id_overlap']}`")
        lines.append(f"- Attempt key uniqueness (`PLAYER` rows): `{ct['attempt_key_uniqueness']}`")
        lines.append(f"- Frame key uniqueness (`PLAYER` rows): `{ct['frame_key_uniqueness']}`")
        lines.append(f"- Cadence stats (`PLAYER` rows): `{ct['cadence']}`")
        lines.append(f"- Physics consistency (`0.05 < dt <= 0.15`): `{ct['physics_consistency']}`")
        lines.append(f"- Unique players by `(combine_position, draft_year, drill_name)`: `{ct['drill_coverage'].get('unique_players_by_combine_position_year_drill')}`")

    pp = payload.get("player_play_audit", {})
    if pp.get("present"):
        lines.extend(["", "## 4. Player Play & Game Tracking Scope (`player_play.csv` / `game_tracking_*.csv`)", ""])
        lines.append(
            f"- `player_play.csv`: `{pp['rows']}` rows, `{pp['unique_game_play_nfl']}` unique `(game_id, play_id, nfl_id)`."
        )
        lines.append(f"- Rows by `(season|season_type)`: `{pp['rows_by_season_and_type']}`")
        lines.append(f"- Matched unique players in `REG` games by `combine_position`: `{pp['unique_matched_players_REG_by_combine_pos']}`")
        lines.append(f"- Matched unique players in `REG` games by `nfl_position`: `{pp['unique_matched_players_REG_by_pos']}`")
        lines.append(f"- Matched unique players with non-null `route_ran` in `REG` games (`combine_position`): `{pp['unique_players_with_nonnull_route_ran_REG_by_combine_pos']}`")
        lines.append(f"- Matched unique players with non-null `route_ran` in `REG` games (`nfl_position`): `{pp['unique_players_with_nonnull_route_ran_REG_by_pos']}`")
        lines.append(f"- `game_tracking_*.csv` unique games by `(season|season_type)`: `{payload.get('game_tracking_games_by_season_type')}`")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory and audit NFL Big Data Bowl 2027 CSVs.")
    parser.add_argument("--raw-dir", type=Path, default=Path("nfl-big-data-bowl-2027"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/summaries"))
    parser.add_argument("--audit-md", type=Path, default=Path("research/schema_audit.md"))
    args = parser.parse_args()
    build_inventory(args.raw_dir, args.out_dir, args.audit_md)


if __name__ == "__main__":
    main()
